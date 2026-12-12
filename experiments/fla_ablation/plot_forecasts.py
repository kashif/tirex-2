"""Generate side-by-side visual forecast diagnostics & learning-curve comparisons
for all 5 TiRex-2 FLA ablation backbones (xlstm, gdn, kda, gla, hgrn2).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

TIREX2_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_ROOT = TIREX2_ROOT.parent
PROJECT_ROOT = REFERENCES_ROOT.parent

os.environ.setdefault("GIFT_EVAL", str(PROJECT_ROOT / "data_cache" / "gift-eval"))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

for _p in (
    TIREX2_ROOT / "src",
    TIREX2_ROOT,
    PROJECT_ROOT,
    REFERENCES_ROOT / "gluonts" / "src",
    REFERENCES_ROOT / "gift-eval" / "src",
    REFERENCES_ROOT / "fev" / "src",
    REFERENCES_ROOT / "TIME" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.fla_ablation.evaluate_ablation import (  # noqa: E402
    _forecast_item_mv,
    _install_pandas3_compat,
    _numeric_seq,
    predict_univariate_batch,
)
from experiments.fla_ablation.train_ablation import QUANTILES  # noqa: E402
from tirex2.base import load_model  # noqa: E402

BACKBONES = ["xlstm", "gdn", "kda", "gla", "hgrn2"]
COLORS = {
    "xlstm": "#4c566a",
    "gdn": "#d08770",
    "kda": "#5e81ac",
    "gla": "#a3be8c",
    "hgrn2": "#b48ead",
    "gdn_slstm": "#ebcb8b",
    "gla_conv": "#88c0d0",
}


def _wql(pred_q: np.ndarray, y: np.ndarray) -> float:
    """Weighted quantile loss for one series: pred_q [Q, H], y [H]."""
    q = np.asarray(QUANTILES, dtype=np.float64)[:, None]
    err = y[None, :] - pred_q
    pinball = 2.0 * np.maximum(q * err, (q - 1.0) * err)
    denom = max(float(np.abs(y).sum()), 1e-6)
    return float(pinball.mean(axis=0).sum() / denom)


def plot_gift_grid(models: dict, backbones: list[str], title_suffix: str, out_path: Path, device: torch.device) -> None:
    _install_pandas3_compat()
    from gift_eval.data import Dataset

    specs = [
        ("electricity/H", "short", 0, 144, "Electricity (Hourly, H=48)"),
        ("solar/H", "short", 2, 144, "Solar (Hourly, H=48)"),
        ("ett1/H", "short", 6, 144, "ETT1 OT (Hourly, H=48)"),
        ("m4_weekly", "short", 12, 104, "M4 Weekly (H=13)"),
    ]

    fig, axes = plt.subplots(len(specs), len(backbones), figsize=(4.2 * len(backbones), 12.5), sharex=False)
    for row_i, (ds_name, term, item_idx, show_ctx, title) in enumerate(specs):
        probe = Dataset(name=ds_name, term=term, to_univariate=False)
        ds = Dataset(name=ds_name, term=term, to_univariate=probe.target_dim != 1)
        inputs = list(ds.test_data.input)
        labels = list(ds.test_data.label)
        idx = min(item_idx, len(inputs) - 1)
        past = np.asarray(inputs[idx]["target"], dtype=np.float32).reshape(-1)
        fut = np.asarray(labels[idx]["target"], dtype=np.float32).reshape(-1)[: ds.prediction_length]
        ctx_len = models[backbones[0]].context_len
        p = past[-ctx_len:]
        if len(p) < ctx_len:
            p = np.concatenate([np.full(ctx_len - len(p), np.nan, dtype=np.float32), p])
        ctx_show = past[-show_ctx:]
        t_ctx = np.arange(-len(ctx_show), 0)
        t_fut = np.arange(0, len(fut))

        for col_i, b in enumerate(backbones):
            ax = axes[row_i, col_i]
            fc = predict_univariate_batch(models[b], p[None, :], ds.prediction_length, device)[0]  # [Q, H]
            wql = _wql(fc, fut)
            c = COLORS.get(b, "#5e81ac")

            ax.plot(t_ctx, ctx_show, color="#2e3440", lw=1.1, label="History")
            ax.plot(t_fut, fut, color="#111111", lw=1.6, ls="--", label="Truth")
            ax.fill_between(t_fut, fc[0], fc[8], color=c, alpha=0.20, label="10–90%")
            ax.fill_between(t_fut, fc[1], fc[7], color=c, alpha=0.35, label="20–80%")
            ax.plot(t_fut, fc[4], color=c, lw=2.0, label="Median")
            ax.axvline(0, color="#888888", lw=0.8, ls=":")
            ax.grid(alpha=0.25)
            if row_i == 0:
                ax.set_title(f"{b.upper()}", fontsize=13, fontweight="bold", color=c)
            if col_i == 0:
                ax.set_ylabel(title, fontsize=10, fontweight="bold")
            ax.text(
                0.03,
                0.92,
                f"WQL={wql:.3f}",
                transform=ax.transAxes,
                fontsize=9,
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.82, ec="#cccccc"),
            )
            if row_i == 0 and col_i == 0:
                ax.legend(loc="lower left", fontsize=7.5, framealpha=0.85)

    fig.suptitle(
        f"Zero-Shot Real Forecasts on GIFT-Eval ({title_suffix})",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_curves_and_mv(
    models: dict,
    backbones: list[str],
    ablation_dir: Path,
    out_path: Path,
    device: torch.device,
) -> None:
    train_summary = json.loads((ablation_dir / "ablation_train_summary.json").read_text())

    fig = plt.figure(figsize=(18, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15])

    # Panel A: Training validation curve (asinh pinball vs step)
    ax0 = fig.add_subplot(gs[0, 0])
    for b in backbones:
        hist = train_summary[b]["history"]
        steps = [h["step"] for h in hist]
        vals = [h["val_pinball_asinh"] for h in hist]
        ax0.plot(steps, vals, marker="o", lw=2.2, color=COLORS.get(b, "#5e81ac"), label=f"{b} ({vals[-1]:.4f})")
    bsz = train_summary[backbones[0]].get("batch_size", 16)
    ax0.set_title("Held-Out Synthetic Validation Curve", fontweight="bold")
    ax0.set_xlabel(f"Training Step (batch_size={bsz})")
    ax0.set_ylabel("Pinball Loss (arcsinh space)")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=9)

    # Panel B: Per-profile validation breakdown
    ax1 = fig.add_subplot(gs[0, 1])
    profiles = ["univariate", "univariate_covariates", "multivariate", "multivariate_covariates"]
    plabels = ["Uni", "Uni+Cov", "MV", "MV+Cov"]
    x = np.arange(len(profiles))
    width = 0.72 / len(backbones)
    for i, b in enumerate(backbones):
        bp = train_summary[b]["final_val"]["by_profile"]
        vals = [bp[p] for p in profiles]
        offset = (i - (len(backbones) - 1) / 2) * width
        ax1.bar(x + offset, vals, width, color=COLORS.get(b, "#5e81ac"), label=b)
    ax1.set_xticks(x)
    ax1.set_xticklabels(plabels)
    ax1.set_ylabel("Final Val Pinball")
    ax1.set_title("Per-Profile Synthetic Validation (lower is better)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    # Panel C: Per-source validation breakdown
    ax2 = fig.add_subplot(gs[0, 2])
    sources = ["kernelsynth", "cauker", "cauker_v2", "sarsim0", "enrich", "reverso_tsi_spikes"]
    slabels = ["Kernel", "CauKer", "CK-V2", "SarSim0", "Enrich", "TSI/Spk"]
    xs = np.arange(len(sources))
    for i, b in enumerate(backbones):
        bs = train_summary[b]["final_val"]["by_source"]
        vals = [bs[s] for s in sources]
        offset = (i - (len(backbones) - 1) / 2) * width
        ax2.bar(xs + offset, vals, width, color=COLORS.get(b, "#5e81ac"), label=b)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabels, fontsize=9)
    ax2.set_ylabel("Final Val Pinball")
    ax2.set_title("Per-Source Synthetic Validation (lower is better)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # Bottom row: Real fev covariate forecast (epf_np) & Real TIME multivariate forecast (SG_PM25/H)
    overlay = [b for b in backbones[:4]]
    ax3 = fig.add_subplot(gs[1, 0:2])
    try:
        import fev

        bench = fev.Benchmark.from_yaml(str(REFERENCES_ROOT / "fev/benchmarks/fev_bench/tasks_mini.yaml"))
        epf_task = next(t for t in bench.tasks if t.dataset_config == "epf_np")
        win = next(iter(epf_task.iter_windows()))
        past_ds, fut_ds = win.get_input_data()
        gt_ds = win.get_ground_truth()
        p_row, f_row, gt_row = past_ds[0], fut_ds[0], gt_ds[0]
        targets = np.stack([_numeric_seq(p_row[col]) for col in epf_task.target_columns], axis=0)
        known_cov = np.stack(
            [np.concatenate([_numeric_seq(p_row[col]), _numeric_seq(f_row[col])]) for col in epf_task.known_dynamic_columns],
            axis=0,
        )
        truth = np.asarray(gt_row[epf_task.target_columns[0]], dtype=np.float32)[: win.horizon]
        show_c = 72
        t_ctx = np.arange(-show_c, 0)
        t_fut = np.arange(0, win.horizon)
        ax3.plot(t_ctx, targets[0, -show_c:], color="#2e3440", lw=1.2, label="History")
        ax3.plot(t_fut, truth, color="#000000", lw=2.0, ls="--", label="Truth")
        for b in overlay:
            fc = _forecast_item_mv(models[b], targets, win.horizon, None, known_cov, device)[0]
            wql = _wql(fc, truth)
            ax3.fill_between(t_fut, fc[0], fc[8], color=COLORS.get(b, "#5e81ac"), alpha=0.12)
            ax3.plot(t_fut, fc[4], color=COLORS.get(b, "#5e81ac"), lw=2.0, label=f"{b} (WQL={wql:.3f})")
        ax3.axvline(0, color="#888888", lw=0.8, ls=":")
        ax3.set_title("fev-bench-mini: EPF Nord Pool (Hourly, H=24, with 2 Known-Future Covariates)", fontweight="bold")
        ax3.grid(alpha=0.25)
        ax3.legend(fontsize=9, loc="upper left")
    except Exception as exc:
        ax3.text(0.5, 0.5, f"epf_np unavailable: {exc}", ha="center", va="center")

    ax4 = fig.add_subplot(gs[1, 2])
    try:
        from timebench.evaluation.data import Dataset as TimeDataset, get_dataset_settings, load_dataset_config

        cfg = load_dataset_config(None)
        settings = get_dataset_settings("SG_PM25/H", "short", cfg)
        tds = TimeDataset(
            name="SG_PM25/H",
            term="short",
            to_univariate=False,
            prediction_length=settings["prediction_length"],
            test_length=settings["test_length"],
            val_length=settings.get("val_length", 0),
            storage_path=PROJECT_ROOT / "data_cache" / "TIME_dataset",
        )
        inp, lbl = next(iter(tds.test_data))
        tgt = np.asarray(inp["target"], dtype=np.float32)
        truth_mv = np.asarray(lbl["target"], dtype=np.float32)[0, : tds.prediction_length]
        show_c = 72
        t_ctx = np.arange(-show_c, 0)
        t_fut = np.arange(0, tds.prediction_length)
        ax4.plot(t_ctx, tgt[0, -show_c:], color="#2e3440", lw=1.2, label="History")
        ax4.plot(t_fut, truth_mv, color="#000000", lw=2.0, ls="--", label="Truth")
        for b in overlay:
            fc = _forecast_item_mv(models[b], tgt, tds.prediction_length, None, None, device)[0]
            wql = _wql(fc, truth_mv)
            ax4.fill_between(t_fut, fc[0], fc[8], color=COLORS.get(b, "#5e81ac"), alpha=0.12)
            ax4.plot(t_fut, fc[4], color=COLORS.get(b, "#5e81ac"), lw=2.0, label=f"{b} (WQL={wql:.3f})")
        ax4.axvline(0, color="#888888", lw=0.8, ls=":")
        ax4.set_title("TIME: SG_PM25/H (5-variate, H=24)", fontweight="bold")
        ax4.grid(alpha=0.25)
        ax4.legend(fontsize=8.5, loc="upper left")
    except Exception as exc:
        ax4.text(0.5, 0.5, f"TIME unavailable: {exc}", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-dir", type=Path, default=TIREX2_ROOT / "output" / "fla_ablation_5k")
    parser.add_argument("--backbones", nargs="+", default=BACKBONES)
    parser.add_argument("--checkpoint-tag", default="best")
    parser.add_argument("--title-suffix", default="5,000 Pure-Synthetic Steps")
    args = parser.parse_args()

    ablation_dir = args.ablation_dir
    plot_dir = ablation_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = {}
    for b in args.backbones:
        fm = load_model(ablation_dir / b / args.checkpoint_tag, device=device.type, cuda_graphs=False)
        models[b] = fm.model.eval()

    plot_gift_grid(models, args.backbones, args.title_suffix, plot_dir / "gift_real_forecasts.png", device)
    plot_curves_and_mv(models, args.backbones, ablation_dir, plot_dir / "curves_and_mv_forecasts.png", device)


if __name__ == "__main__":
    main()
