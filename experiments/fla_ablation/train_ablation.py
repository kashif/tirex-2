"""Controlled scratch-training ablation for TiRex-2 with drop-in FLA time mixers.

Replaces ONLY the recurrent cell inside ``BiXLSTM`` with Flash-Linear-Attention
layers (``GatedDeltaNet``, ``KimiDeltaAttention``, ``GatedLinearAttention``,
``HGRN2Attention``) while keeping 100% of TiRex-2 identical:
  - Arcsinh binary-aware scaler
  - Patch tokenizer (P=32, left-padded) + NaN-mask ResidualBlock embedder
  - Bidirectional known-future covariate path (weight-shared reverse cell + 2D->D combiner)
  - SwiGLU FFN inside time mixer
  - Leakage-safe grouped variate AttentionBlock + 4x MLP
  - ResidualBlock quantile output head & native next-patch alignment (token i -> patch i+1)

Every trained model is saved as a native TiRex-2 safetensors checkpoint
(``config.json`` + ``model.safetensors``) directly loadable with ``tirex2.load_model``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# Keep Triton kernel cache pinned to ~/.triton/cache so torch.compile on ResidualBlock
# does not redirect FLA kernels into a cold /tmp/torchinductor_* cache.
os.environ.setdefault("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch
from safetensors.torch import load_model as load_safetensors_model, save_model

TIREX2_ROOT = Path(__file__).resolve().parents[2]
if str(TIREX2_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(TIREX2_ROOT / "src"))
if str(TIREX2_ROOT) not in sys.path:
    sys.path.insert(0, str(TIREX2_ROOT))

from experiments.fla_ablation.synthetic_data import (  # noqa: E402
    DEFAULT_SOURCE_WEIGHTS,
    SyntheticBatch,
    SyntheticMixtureLoader,
    _dict_to_batch,
    build_shared_stream,
    build_validation_suite,
)
from tirex2.model.tirex2 import TiRex2  # noqa: E402

QUANTILES: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

BACKBONE_RECIPES: dict[str, dict[str, Any]] = {
    "xlstm": {
        "templates": {"mlstm": ("bi-mlstm", None), "slstm": ("bi-slstm", None)},
        "pattern": ["mlstm", "slstm"],
    },
    "gdn": {
        "templates": {"gdn": ("bi-gdn", None)},
        "pattern": ["gdn"],
    },
    "kda": {
        "templates": {"kda": ("bi-kda", None)},
        "pattern": ["kda"],
    },
    "gla": {
        "templates": {"gla": ("bi-gla", None)},
        "pattern": ["gla"],
    },
    "hgrn2": {
        "templates": {"hgrn2": ("bi-hgrn2", None)},
        "pattern": ["hgrn2"],
    },
    # Mechanism isolation controls (delta-rule vs causal short depthwise conv)
    "gdn_noconv": {
        "templates": {"gdn_noconv": ("bi-gdn", {"use_short_conv": False})},
        "pattern": ["gdn_noconv"],
    },
    "kda_noconv": {
        "templates": {"kda_noconv": ("bi-kda", {"use_short_conv": False})},
        "pattern": ["kda_noconv"],
    },
    "gla_conv": {
        "templates": {"gla_conv": ("bi-gla", {"use_short_conv": True})},
        "pattern": ["gla_conv"],
    },
    # TiRex-2 hybrid recipe: replace mLSTM with GDN while keeping sLSTM
    "gdn_slstm": {
        "templates": {"gdn": ("bi-gdn", None), "slstm": ("bi-slstm", None)},
        "pattern": ["gdn", "slstm"],
    },
}


def build_tirex2_config(
    backbone: str,
    embedding_dim: int = 256,
    num_blocks: int = 4,
    num_heads: int = 4,
    patch_size: int = 32,
    context_len: int = 1024,
    future_len: int = 64,
    input_ff_dim: int = 512,
    h_expand: float = 2.0,
    dropout: float = 0.05,
    device: str = "cuda",
) -> dict[str, Any]:
    """Build a JSON-serializable TiRex-2 config dict for the requested backbone."""
    if backbone not in BACKBONE_RECIPES:
        raise ValueError(f"Unknown backbone {backbone!r}. Choose from {sorted(BACKBONE_RECIPES)}")
    spec = BACKBONE_RECIPES[backbone]
    templates: dict[str, Any] = {}
    for tmpl_name, (model_type, fla_kwargs) in spec["templates"].items():
        tm_cfg: dict[str, Any] = {
            "model_type": model_type,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_slstm_heads": num_heads,
            "device": device,
        }
        if fla_kwargs is not None:
            tm_cfg["fla_kwargs"] = fla_kwargs
        templates[tmpl_name] = {
            "time_mixer": tm_cfg,
            "variate_mixer": {
                "embedding_dim": embedding_dim,
                "num_heads": num_heads,
                "use_flex_attention": False,
            },
            "dropout": dropout,
            "eps": 1e-6,
        }
    pattern = spec["pattern"]
    recipe = [pattern[i % len(pattern)] for i in range(num_blocks)]

    return {
        "stack_config": {"templates": templates, "recipe": recipe},
        "num_blocks": num_blocks,
        "embedding_dim": embedding_dim,
        "input_patch_size": patch_size,
        "output_patch_size": patch_size,
        "quantiles": list(QUANTILES),
        "tokenizer_cfg": {
            "output_patch_size": patch_size,
            "input_patch_size": patch_size,
            "input_patch_stride": patch_size,
        },
        "scaler_cfg": {"use_arcsinh": True, "binaryaware": True},
        "h_expand": h_expand,
        "context_len": context_len,
        "future_len": future_len,
        "input_ff_dim": input_ff_dim,
        "act_func": "SiLU",
        "dropout": dropout,
        "use_qk_norm": True,
        "stack_out_norm_config": {"eps": 1e-6},
        "tta_sign_flip": False,
        "tta_diff": False,
        "device": device,
    }


def count_params(model: TiRex2) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    variate = sum(
        p.numel()
        for blk in model.stack
        for p in blk.variate_mixer.parameters()
        if p.requires_grad
    )
    time_cell = sum(
        p.numel()
        for blk in model.stack
        for p in blk.time_mixer.fwd_cell.parameters()
        if p.requires_grad
    )
    return {
        "total_params": total,
        "univariate_active_params": total - variate,
        "variate_mixer_params": variate,
        "time_cell_params": time_cell,
    }


def pack_tirex2_batch(
    batch: SyntheticBatch,
    context_len: int,
    future_len: int,
    patch_size: int,
    block_mask_prob: float = 0.0,
    rng: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Pack a SyntheticBatch into TiRex-2's native flattened variate layout.

    Returns ``(model_batch, y_full, target_mask)`` where:
      - ``model_batch["x"]`` has shape ``[B*V, context_len + future_len]`` with NaN
        masking in the future window for targets & past-only covariates (and optional
        contiguous block masking inside target context during training).
      - ``y_full`` has shape ``[B*V, context_len + future_len]`` containing unmasked
        ground truth values for targets.
      - ``target_mask`` has shape ``[B*V]`` bool.
    """
    B, V_t, C = batch.past_target.shape
    H = batch.future_target.shape[-1]
    assert C == context_len and H == future_len, f"Expected ({context_len}, {future_len}), got ({C}, {H})"
    device = batch.past_target.device
    dtype = batch.past_target.dtype

    target_full = torch.cat([batch.past_target, batch.future_target], dim=-1)  # [B, V_t, C+H]
    target_in = torch.cat(
        [batch.past_target, torch.full((B, V_t, H), float("nan"), device=device, dtype=dtype)],
        dim=-1,
    )

    # TiRex-style contiguous block masking inside context for target variates during training
    if block_mask_prob > 0.0:
        n_ctx_patches = context_len // patch_size
        if n_ctx_patches >= 6:
            do_mask = torch.rand((B, V_t), generator=rng, device="cpu") < block_mask_prob
            if do_mask.any():
                target_in = target_in.clone()
                for b in range(B):
                    for v in range(V_t):
                        if do_mask[b, v]:
                            width_patches = int(torch.randint(1, 3, (1,), generator=rng).item())
                            start_patch = int(
                                torch.randint(2, n_ctx_patches - width_patches - 1, (1,), generator=rng).item()
                            )
                            s = start_patch * patch_size
                            e = (start_patch + width_patches) * patch_size
                            target_in[b, v, s:e] = float("nan")

    in_rows = [target_in]
    full_rows = [target_full]
    V_p = 0
    V_f = 0

    if batch.past_covariates is not None:
        V_p = batch.past_covariates.shape[1]
        past_cov_in = torch.cat(
            [batch.past_covariates, torch.full((B, V_p, H), float("nan"), device=device, dtype=dtype)],
            dim=-1,
        )
        in_rows.append(past_cov_in)
        full_rows.append(past_cov_in)

    if batch.future_covariates is not None:
        V_f = batch.future_covariates.shape[1]
        in_rows.append(batch.future_covariates)
        full_rows.append(batch.future_covariates)

    V_total = V_t + V_p + V_f
    x_in = torch.cat(in_rows, dim=1).reshape(B * V_total, context_len + future_len)
    y_full = torch.cat(full_rows, dim=1).reshape(B * V_total, context_len + future_len)

    target_mask = torch.zeros((B, V_total), dtype=torch.bool, device=device)
    target_mask[:, :V_t] = True
    target_mask = target_mask.reshape(B * V_total)

    group_vector = torch.arange(B, device=device)[:, None].expand(B, V_total).reshape(B * V_total)

    model_batch = {
        "x": x_in,
        "group_vector": group_vector,
        "target_mask": target_mask,
    }
    return model_batch, y_full, target_mask


def pinball_loss(
    pred: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor, max_abs_target: float = 20.0
) -> torch.Tensor:
    """Mean 2x pinball loss over finite, non-degenerate entries.

    ``pred``: ``[N, Q, T]``, ``target``: ``[N, T]``, ``quantiles``: ``[Q]``.
    """
    q = quantiles.to(device=pred.device, dtype=torch.float32)[None, :, None]
    tgt = target.float()[:, None, :]
    err = tgt - pred.float()
    valid = torch.isfinite(err) & (tgt.abs() <= max_abs_target)
    losses = 2.0 * torch.maximum(q * err, (q - 1.0) * err)
    return torch.where(valid, losses, 0.0).sum() / valid.sum().clamp_min(1)


def forward_tirex2_scaled(
    model: TiRex2,
    model_batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Run TiRex-2 forward up to scaled quantile predictions ``[B*V, Q, T_total]`` (before sinh)."""
    x, group_vector, target_mask, known_cov_mask, scaler_state, tokenizer_state = model._prepare_forward(model_batch)
    x = model._build_stack_fn(group_vector, target_mask, known_cov_mask)(x)
    x = model._split_quantiles(x)
    x = model.tokenizer.output_transform(x, tokenizer_state)  # [B*V, Q, T_total]
    return x, scaler_state


def compute_training_loss(
    model: TiRex2,
    batch: SyntheticBatch,
    dense_weight: float = 0.5,
    block_mask_prob: float = 0.5,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute native TiRex-2 shifted quantile loss in arcsinh-standardized space."""
    P = model.output_patch_size
    H = model.future_len
    model_batch, y_full, target_mask = pack_tirex2_batch(
        batch,
        context_len=model.context_len,
        future_len=H,
        patch_size=P,
        block_mask_prob=block_mask_prob,
        rng=rng,
    )
    pred_scaled, scaler_state = forward_tirex2_scaled(model, model_batch)
    y_scaled = model.scaler.scale_with(y_full, scaler_state)

    # Native TiRex-2 alignment: token i predicts patch i + 1
    pred_shifted = pred_scaled[target_mask, :, :-P]  # [N_t, Q, C + H - P]
    y_shifted = y_scaled[target_mask, P:]  # [N_t, C + H - P]

    fut_loss = pinball_loss(pred_shifted[:, :, -H:], y_shifted[:, -H:], model.quantiles)
    if dense_weight > 0.0:
        ctx_loss = pinball_loss(pred_shifted[:, :, :-H], y_shifted[:, :-H], model.quantiles)
        total = fut_loss + dense_weight * ctx_loss
        return total, float(fut_loss.detach()), float(ctx_loss.detach())
    return fut_loss, float(fut_loss.detach()), 0.0


@torch.no_grad()
def evaluate_validation_suite(
    model: TiRex2,
    val_suite: list[dict[str, np.ndarray | str]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact future-horizon pinball loss in arcsinh-standardized & z-score spaces."""
    was_training = model.training
    model.eval()
    P = model.output_patch_size
    H = model.future_len

    by_profile: dict[str, list[float]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    all_asinh: list[float] = []
    all_zscore: list[float] = []

    for raw in val_suite:
        batch = _dict_to_batch(raw, device)
        model_batch, y_full, target_mask = pack_tirex2_batch(
            batch, context_len=model.context_len, future_len=H, patch_size=P, block_mask_prob=0.0
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred_scaled, scaler_state = forward_tirex2_scaled(model, model_batch)
        y_scaled = model.scaler.scale_with(y_full, scaler_state)
        pred_fut_scaled = pred_scaled[target_mask, :, :-P][:, :, -H:]
        y_fut_scaled = y_scaled[target_mask, P:][:, -H:]
        loss_asinh = float(pinball_loss(pred_fut_scaled, y_fut_scaled, model.quantiles))

        # Also evaluate in linear z-score space (un-arcsinh'd, normalized by context loc/scale)
        pred_raw = model.scaler.re_scale(pred_scaled, scaler_state)[target_mask, :, :-P][:, :, -H:]
        loc, scale, _ = scaler_state
        loc_t = loc[target_mask]
        scale_t = scale[target_mask]
        pred_z = (pred_raw.float() - loc_t[:, None, :]) / scale_t[:, None, :]
        y_z = (y_full[target_mask, -H:].float() - loc_t) / scale_t
        loss_z = float(pinball_loss(pred_z, y_z, model.quantiles, max_abs_target=1e6))

        all_asinh.append(loss_asinh)
        all_zscore.append(loss_z)
        by_profile[batch.profile].append(loss_asinh)
        by_source[batch.source].append(loss_asinh)

    if was_training:
        model.train()

    return {
        "val_pinball_asinh": float(np.mean(all_asinh)),
        "val_pinball_zscore": float(np.mean(all_zscore)),
        "by_profile": {k: float(np.mean(v)) for k, v in sorted(by_profile.items())},
        "by_source": {k: float(np.mean(v)) for k, v in sorted(by_source.items())},
    }


def lr_schedule(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return min_lr + (peak_lr - min_lr) * cosine


def train_backbone(
    backbone: str,
    args: argparse.Namespace,
    val_suite: list[dict[str, np.ndarray | str]],
    shared_stream: list[dict[str, np.ndarray | str]] | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output_dir / backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    cfg = build_tirex2_config(
        backbone=backbone,
        embedding_dim=args.embedding_dim,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        context_len=args.context_len,
        future_len=args.future_len,
        input_ff_dim=args.input_ff_dim,
        h_expand=args.h_expand,
        dropout=args.dropout,
        device=device.type,
    )
    model = TiRex2(**cfg).to(device)
    if args.init_from is not None:
        init_ckpt = args.init_from / backbone / args.init_tag / "model.safetensors"
        if not init_ckpt.exists():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {init_ckpt}")
        load_safetensors_model(model, str(init_ckpt), device=str(device))
        print(f"  -> Loaded warm-start weights from {init_ckpt}", flush=True)
    param_info = count_params(model)
    print(
        f"\n=== [{backbone}] total={param_info['total_params']/1e6:.2f}M "
        f"(uni={param_info['univariate_active_params']/1e6:.2f}M, "
        f"cell={param_info['time_cell_params']/1e6:.2f}M) ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    if shared_stream is not None:
        loader = None
        iterator = (_dict_to_batch(raw, device) for raw in shared_stream)
    else:
        loader = SyntheticMixtureLoader(
            context_len=args.context_len,
            future_len=args.future_len,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed + 10_000,
            source_weights=tuple(args.source_weights),
            num_workers=args.num_workers,
            prefetch=args.prefetch,
            cauker_v2_examples_per_scm=args.cauker_v2_examples_per_scm,
            real_data_dir=args.real_data_dir if args.real_prob > 0.0 else None,
            real_prob=args.real_prob,
        )
        iterator = iter(loader)
    mask_rng = torch.Generator(device="cpu").manual_seed(args.seed + 20_000)

    # Measure warmup + steady-state training speed cleanly
    model.train()
    history: list[dict[str, Any]] = []
    running_fut: list[float] = []
    running_ctx: list[float] = []
    t_start = time.perf_counter()
    t_val_total = 0.0
    t_after_warmup = None
    best_val = float("inf")
    best_step = 0

    try:
        for step in range(1, args.steps + 1):
            batch = next(iterator)
            cur_lr = lr_schedule(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, fut_l, ctx_l = compute_training_loss(
                    model,
                    batch,
                    dense_weight=args.dense_weight,
                    block_mask_prob=args.block_mask_prob,
                    rng=mask_rng,
                )

            if not torch.isfinite(loss):
                print(f"[{backbone}] WARNING non-finite loss at step {step}; skipping update", flush=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            if step == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_after_warmup = time.perf_counter()

            running_fut.append(fut_l)
            running_ctx.append(ctx_l)

            if step % args.log_every == 0 or step == 1 or step == args.steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t_start
                steady_sps = (
                    (step - 5) / max(time.perf_counter() - t_after_warmup, 1e-6)
                    if t_after_warmup is not None and step > 5
                    else step / max(elapsed, 1e-6)
                )
                mean_fut = float(np.mean(running_fut[-args.log_every :]))
                mean_ctx = float(np.mean(running_ctx[-args.log_every :]))
                print(
                    f"[{backbone:6s}] step {step:5d}/{args.steps} | lr={cur_lr:.2e} | "
                    f"fut={mean_fut:.4f} ctx={mean_ctx:.4f} | {steady_sps:.1f} step/s | {elapsed:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                t_v0 = time.perf_counter()
                val_res = evaluate_validation_suite(model, val_suite, device)
                t_val_total += time.perf_counter() - t_v0
                val_res["step"] = step
                val_res["elapsed_s"] = time.perf_counter() - t_start
                val_res["train_fut_recent"] = float(np.mean(running_fut[-args.log_every :]))
                history.append(val_res)
                _ptag = {
                    "univariate": "uni",
                    "univariate_covariates": "uni+c",
                    "multivariate": "mv",
                    "multivariate_covariates": "mv+c",
                }
                print(
                    f"  -> [{backbone:6s}] VAL@{step}: asinh={val_res['val_pinball_asinh']:.4f} "
                    f"z={val_res['val_pinball_zscore']:.4f} | "
                    + " ".join(f"{_ptag.get(k, k)}={v:.4f}" for k, v in val_res["by_profile"].items()),
                    flush=True,
                )
                if val_res["val_pinball_asinh"] < best_val:
                    best_val = val_res["val_pinball_asinh"]
                    best_step = step
                    save_native_checkpoint(model, cfg, out_dir / "best")
            if args.save_milestones and step in args.save_milestones:
                save_native_checkpoint(model, cfg, out_dir / f"step_{step}")
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start
    train_only_time = max(total_time - t_val_total, 1e-6)
    steady_steps_per_sec = (
        (args.steps - 5) / max((time.perf_counter() - t_after_warmup) - t_val_total, 1e-6)
        if t_after_warmup is not None and args.steps > 5
        else args.steps / train_only_time
    )

    save_native_checkpoint(model, cfg, out_dir / "final")

    final_val = history[-1] if history else evaluate_validation_suite(model, val_suite, device)
    summary = {
        "backbone": backbone,
        **param_info,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "context_len": args.context_len,
        "future_len": args.future_len,
        "embedding_dim": args.embedding_dim,
        "num_blocks": args.num_blocks,
        "num_heads": args.num_heads,
        "total_train_seconds": total_time,
        "steady_steps_per_sec": steady_steps_per_sec,
        "best_val_asinh": best_val,
        "best_step": best_step,
        "final_val": final_val,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def save_native_checkpoint(model: TiRex2, cfg: dict[str, Any], ckpt_dir: Path) -> None:
    """Save native TiRex-2 checkpoint (config.json + model.safetensors) loadable by tirex2.load_model."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    save_model(model, str(ckpt_dir / "model.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TiRex-2 FLA drop-in ablation models from scratch.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=tuple(BACKBONE_RECIPES),
        default=["xlstm", "gdn", "kda", "gla", "hgrn2"],
    )
    parser.add_argument("--output-dir", type=Path, default=TIREX2_ROOT / "output" / "fla_ablation")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--context-len", type=int, default=1024)
    parser.add_argument("--future-len", type=int, default=64)
    parser.add_argument("--input-ff-dim", type=int, default=512)
    parser.add_argument("--h-expand", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=0.5)
    parser.add_argument("--block-mask-prob", type=float, default=0.5)
    parser.add_argument("--source-weights", nargs=6, type=float, default=list(DEFAULT_SOURCE_WEIGHTS))
    parser.add_argument("--real-data-dir", type=Path, default=None, help="Optional de-leaked real pretraining cache dir.")
    parser.add_argument("--real-prob", type=float, default=0.0, help="Fraction of batches sampled from real_data_dir (e.g. 0.5).")
    parser.add_argument("--init-from", type=Path, default=None, help="Optional ablation dir to warm-start weights from (<dir>/<backbone>/<init-tag>/model.safetensors).")
    parser.add_argument("--init-tag", type=str, default="best", help="Checkpoint tag under --init-from (default: best).")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=16)
    parser.add_argument("--preload-stream", action="store_true", help="Pre-materialize the exact shared training stream in RAM once for all backbones.")
    parser.add_argument("--preload-workers", type=int, default=12)
    parser.add_argument("--cauker-v2-examples-per-scm", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-milestones", nargs="*", type=int, default=[], help="Optional extra step checkpoints to save (e.g. 30000).")
    parser.add_argument("--skip-existing", action="store_true", help="Skip backbones that already have final/model.safetensors.")
    parser.add_argument("--val-batches-per-cell", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Building fixed held-out synthetic validation suite...", flush=True)
    t0 = time.perf_counter()
    val_suite = build_validation_suite(
        context_len=args.context_len,
        future_len=args.future_len,
        batch_size=args.batch_size,
        seed=args.seed + 999_001,
        batches_per_cell=args.val_batches_per_cell,
    )
    print(f"Built {len(val_suite)} held-out validation batches in {time.perf_counter()-t0:.1f}s.", flush=True)

    all_summaries = {}
    summary_file = args.output_dir / "ablation_train_summary.json"
    if summary_file.exists():
        try:
            all_summaries = json.loads(summary_file.read_text())
        except Exception:
            all_summaries = {}

    shared_stream = None
    if args.preload_stream:
        print(f"Pre-materializing shared {args.steps}-step synthetic stream with {args.preload_workers} workers...", flush=True)
        t_s0 = time.perf_counter()
        shared_stream = build_shared_stream(
            num_batches=args.steps,
            context_len=args.context_len,
            future_len=args.future_len,
            batch_size=args.batch_size,
            seed=args.seed + 10_000,
            source_weights=tuple(args.source_weights),
            num_workers=args.preload_workers,
            cauker_v2_examples_per_scm=args.cauker_v2_examples_per_scm,
        )
        print(f"Preloaded {len(shared_stream)} shared batches in {time.perf_counter()-t_s0:.1f}s.", flush=True)

    for backbone in args.backbones:
        if args.skip_existing and (args.output_dir / backbone / "final" / "model.safetensors").exists() and backbone in all_summaries:
            print(f"\n=== [{backbone}] already finished; skipping (--skip-existing) ===", flush=True)
            continue
        res = train_backbone(backbone, args, val_suite, shared_stream=shared_stream)
        all_summaries[backbone] = res
        summary_file.write_text(json.dumps(all_summaries, indent=2))

    print("\n=== TRAINING SUMMARY ===", flush=True)
    print(f"{'Backbone':10s} | {'Params(M)':>9s} | {'Uni(M)':>7s} | {'Step/s':>7s} | {'BestAsinh':>9s} | {'FinalZ':>8s} | {'Time(s)':>8s}")
    for b in args.backbones:
        s = all_summaries[b]
        print(
            f"{b:10s} | {s['total_params']/1e6:9.2f} | {s['univariate_active_params']/1e6:7.2f} | "
            f"{s['steady_steps_per_sec']:7.1f} | {s['best_val_asinh']:9.4f} | "
            f"{s['final_val']['val_pinball_zscore']:8.4f} | {s['total_train_seconds']:8.1f}"
        )


if __name__ == "__main__":
    main()
