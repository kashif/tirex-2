"""Evaluate trained TiRex-2 FLA ablation checkpoints on:
  1. Held-out synthetic validation suite (per-profile & per-source pinball)
  2. Bidirectional known-future covariate sensitivity diagnostic (real vs shuffled covariates)
  3. Zero-shot GIFT-Eval Short Mix (5 standard datasets) + Broad GIFT-Eval Short (30 datasets)
  4. Zero-shot fev-bench-mini (native multivariate + covariates, if cached locally)

All checkpoints are loaded through native ``tirex2.load_model``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    PROJECT_ROOT / "light2026" / "src",
    REFERENCES_ROOT / "gluonts" / "src",
    REFERENCES_ROOT / "gift-eval" / "src",
    REFERENCES_ROOT / "fev" / "src",
    REFERENCES_ROOT / "TIME" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.fla_ablation.synthetic_data import (  # noqa: E402
    _dict_to_batch,
    build_validation_suite,
)
from experiments.fla_ablation.train_ablation import (  # noqa: E402
    QUANTILES,
    evaluate_validation_suite,
    forward_tirex2_scaled,
    pack_tirex2_batch,
    pinball_loss,
)
from tirex2.base import load_model  # noqa: E402
from tirex2.model.tirex2 import TiRex2  # noqa: E402

GIFT_SHORT_MIX: list[tuple[str, str]] = [
    ("m4_weekly", "short"),
    ("m4_daily", "short"),
    ("electricity/H", "short"),
    ("solar/H", "short"),
    ("us_births/M", "short"),
]

GIFT_BROAD_SHORT: list[str] = [
    "bitbrains_rnd/H",
    "bitbrains_fast_storage/H",
    "hierarchical_sales/D",
    "bitbrains_rnd/5T",
    "bitbrains_fast_storage/5T",
    "solar/10T",
    "solar/H",
    "hierarchical_sales/W",
    "ett1/D",
    "ett1/W",
    "solar/D",
    "bizitobs_l2c/H",
    "ett1/H",
    "ett1/15T",
    "solar/W",
    "ett2/D",
    "ett2/W",
    "electricity/15T",
    "bizitobs_l2c/5T",
    "electricity/H",
    "ett2/H",
    "ett2/15T",
    "electricity/D",
    "electricity/W",
    "jena_weather/D",
    "jena_weather/H",
    "jena_weather/10T",
    "us_births/D",
    "us_births/M",
    "us_births/W",
]


@torch.no_grad()
def covariate_sensitivity_diagnostic(
    model: TiRex2,
    val_suite: list[dict[str, np.ndarray | str]],
    device: torch.device,
) -> dict[str, float]:
    """Compare future pinball with real vs batch-rolled known-future covariates."""
    model.eval()
    P = model.output_patch_size
    H = model.future_len
    real_losses, shuf_losses = [], []

    for raw in val_suite:
        if raw["profile"] not in ("univariate_covariates", "multivariate_covariates"):
            continue
        batch = _dict_to_batch(raw, device)
        assert batch.future_covariates is not None

        def _eval_batch(b):
            mb, y_full, tmask = pack_tirex2_batch(b, model.context_len, H, P, block_mask_prob=0.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred_s, sstate = forward_tirex2_scaled(model, mb)
            y_s = model.scaler.scale_with(y_full, sstate)
            return float(pinball_loss(pred_s[tmask, :, :-P][:, :, -H:], y_s[tmask, P:][:, -H:], model.quantiles))

        real_losses.append(_eval_batch(batch))
        rolled = batch.future_covariates.roll(shifts=1, dims=0)
        batch_shuf = type(batch)(
            past_target=batch.past_target,
            future_target=batch.future_target,
            past_covariates=batch.past_covariates,
            future_covariates=rolled,
            source=batch.source,
            profile=batch.profile,
        )
        shuf_losses.append(_eval_batch(batch_shuf))

    real_m = float(np.mean(real_losses))
    shuf_m = float(np.mean(shuf_losses))
    return {
        "cov_real_pinball": real_m,
        "cov_shuffled_pinball": shuf_m,
        "cov_gain_abs": shuf_m - real_m,
        "cov_gain_pct": 100.0 * (shuf_m - real_m) / max(shuf_m, 1e-8),
    }


@torch.no_grad()
def predict_univariate_batch(
    model: TiRex2,
    contexts: np.ndarray,
    prediction_length: int,
    device: torch.device,
) -> np.ndarray:
    """Fast batched univariate prediction using TiRex-2's exact native alignment.

    ``contexts``: ``[B, C]`` float32 (may contain leading NaNs).
    Returns sorted quantile predictions ``[B, Q, prediction_length]`` in raw data units.
    """
    B, C = contexts.shape
    H = model.future_len
    P = model.output_patch_size
    assert prediction_length <= H, f"prediction_length={prediction_length} > future_len={H}"

    x_ctx = torch.from_numpy(contexts).to(device=device, dtype=torch.float32)
    fut_nan = torch.full((B, H), float("nan"), device=device, dtype=torch.float32)
    x_in = torch.cat([x_ctx, fut_nan], dim=-1)
    batch = {
        "x": x_in,
        "group_vector": torch.arange(B, device=device),
        "target_mask": torch.ones(B, dtype=torch.bool, device=device),
    }
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = model(batch)  # [B, Q, C+H]
    pred = pred[..., :-P][:, :, -H:][:, :, :prediction_length]
    pred = pred.float().sort(dim=1).values
    # Safety fallback for any rare non-finite forecast
    if not torch.isfinite(pred).all():
        finite_ctx = torch.where(torch.isfinite(x_ctx), x_ctx, torch.zeros_like(x_ctx))
        last_val = finite_ctx[:, -1:].unsqueeze(1).expand_as(pred)
        pred = torch.where(torch.isfinite(pred), pred, last_val)
    return pred.cpu().numpy()


def _install_pandas3_compat() -> None:
    """Coerce numpy.str_ and legacy pandas<2.2 freq aliases (H/T/S/M/Q/A) for GluonTS & GIFT-Eval."""
    import re
    import pandas as pd
    import pandas.tseries.frequencies as pf
    import gluonts.dataset.common as gcommon

    if getattr(pf.to_offset, "_tirex2_patched", False):
        return

    remap = {
        "A": "YE", "AS": "YS", "BA": "BYE", "BAS": "BYS", "Y": "YE",
        "M": "ME", "BM": "BME", "MS": "MS",
        "Q": "QE", "BQ": "BQE",
        "H": "h", "BH": "bh", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns",
    }
    period_remap = {
        "H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns",
        "A": "Y", "M": "M", "Q": "Q",
    }

    def _fix_offset(freq):
        if freq is None:
            return None
        if not isinstance(freq, str):
            if hasattr(freq, "__str__") and type(freq).__name__ in ("str_", "bytes_"):
                freq = str(freq)
            else:
                return freq
        m = re.match(r"^(\d*)([A-Za-z]+)(.*)$", freq)
        if m:
            mult, base, rest = m.groups()
            base = remap.get(base.upper(), base)
            freq = f"{mult}{base}{rest}"
        return freq

    def _fix_period(freq):
        if freq is None:
            return None
        freq = str(freq)
        m = re.match(r"^(\d*)([A-Za-z]+)(.*)$", freq)
        if m:
            mult, base, rest = m.groups()
            base = period_remap.get(base.upper(), base)
            freq = f"{mult}{base}{rest}"
        return freq

    _orig_to_offset = pf.to_offset

    def _patched_to_offset(freq=None, *a, **k):
        return _orig_to_offset(_fix_offset(freq), *a, **k)

    _patched_to_offset._tirex2_patched = True
    pf.to_offset = _patched_to_offset
    for modname in ("pandas", "gift_eval.data", "gluonts.time_feature", "gluonts.time_feature._base"):
        mod = sys.modules.get(modname)
        if mod is not None and getattr(mod, "to_offset", None) is _orig_to_offset:
            mod.to_offset = _patched_to_offset

    _orig_as_period = gcommon._as_period

    def _patched_as_period(val, freq):
        return _orig_as_period(val, _fix_period(freq))

    gcommon._as_period = _patched_as_period


def eval_gift_short_mix(
    model: TiRex2,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate on the 5-dataset GIFT-Eval-Short-Mix benchmark."""
    _install_pandas3_compat()
    from gift_eval.data import Dataset
    from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
    from gluonts.model import evaluate_forecasts
    from gluonts.model.forecast import QuantileForecast
    from gluonts.time_feature import get_seasonality

    ctx_len = model.context_len
    q_keys = [str(q) for q in QUANTILES]
    per_ds = []
    crps_vals, mase_vals = [], []
    total_infer_s = 0.0
    total_vals = 0

    for ds_name, term in GIFT_SHORT_MIX:
        probe = Dataset(name=ds_name, term=term, to_univariate=False)
        ds = Dataset(name=ds_name, term=term, to_univariate=probe.target_dim != 1)
        PL = ds.prediction_length
        try:
            seasonality = get_seasonality(str(ds.freq)) or 1
        except Exception:
            seasonality = 1

        inputs = list(ds.test_data.input)
        labels = list(ds.test_data.label)
        ctxs = []
        for it in inputs:
            t = np.asarray(it["target"], dtype=np.float32).reshape(-1)
            p = t[-ctx_len:]
            if len(p) < ctx_len:
                p = np.concatenate([np.full(ctx_len - len(p), np.nan, dtype=np.float32), p])
            ctxs.append(p)
        ctx_arr = np.stack(ctxs, axis=0)

        fcs = []
        for i in range(0, len(ctx_arr), batch_size):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = predict_univariate_batch(model, ctx_arr[i : i + batch_size], PL, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_infer_s += time.perf_counter() - t0
            total_vals += preds.shape[0] * preds.shape[1] * preds.shape[2]
            for j in range(preds.shape[0]):
                it = inputs[i + j]
                t_len = np.asarray(it["target"]).shape[-1]
                fcs.append(
                    QuantileForecast(
                        forecast_arrays=preds[j],
                        forecast_keys=q_keys,
                        start_date=it["start"] + t_len,
                        item_id=it.get("item_id"),
                    )
                )

        td = SimpleNamespace(input=inputs, label=labels)
        res = evaluate_forecasts(
            fcs,
            test_data=td,
            metrics=[MASE(forecast_type="0.5"), MeanWeightedSumQuantileLoss(quantile_levels=list(QUANTILES))],
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=seasonality,
        )
        crps = float(res["mean_weighted_sum_quantile_loss"].iloc[0])
        mase = float(res["MASE[0.5]"].iloc[0])
        crps_vals.append(crps)
        mase_vals.append(mase)
        per_ds.append({"dataset": ds_name, "horizon": PL, "crps": crps, "mase": mase})

    return {
        "crps_mean": float(np.mean(crps_vals)),
        "mase_mean": float(np.mean(mase_vals)),
        "crps_geomean": float(np.exp(np.mean(np.log(np.maximum(crps_vals, 1e-12))))),
        "mase_geomean": float(np.exp(np.mean(np.log(np.maximum(mase_vals, 1e-12))))),
        "inference_seconds": total_infer_s,
        "forecast_values_per_second": total_vals / max(total_infer_s, 1e-12),
        "per_dataset": per_ds,
    }


def eval_gift_broad_short(
    model: TiRex2,
    device: torch.device,
    batch_size: int = 256,
    max_series_per_ds: int = 256,
) -> dict[str, Any]:
    """Evaluate across the 30-dataset broad GIFT-Eval short suite vs Chronos-2 reference."""
    _install_pandas3_compat()
    import pandas as pd
    from gift_eval.data import Dataset
    from gluonts.ev.metrics import MeanWeightedSumQuantileLoss
    from gluonts.model import evaluate_forecasts
    from gluonts.model.forecast import QuantileForecast
    from gluonts.time_feature import get_seasonality

    c2_csv = REFERENCES_ROOT / "gift-eval" / "results" / "Chronos-2" / "all_results.csv"
    if not c2_csv.exists():
        c2_csv = REFERENCES_ROOT / "gift-eval" / "results" / "chronos-2" / "all_results.csv"
    c2_map: dict[str, float] = {}
    if c2_csv.exists():
        df = pd.read_csv(c2_csv)
        col = "eval_metrics/mean_weighted_sum_quantile_loss"
        c2_map = {r["dataset"]: float(r[col]) for _, r in df.iterrows()}

    def _c2_lookup(name: str) -> float | None:
        base, freq = (name.split("/") + [None])[:2]
        for k, v in c2_map.items():
            kp = k.split("/")
            if kp[0] == base and kp[-1] == "short" and (freq is None or (len(kp) == 3 and kp[1] == freq)):
                return v
        return None

    ctx_len = model.context_len
    q_keys = [str(q) for q in QUANTILES]
    metric = [MeanWeightedSumQuantileLoss(quantile_levels=list(QUANTILES))]
    rows = []

    for name in GIFT_BROAD_SHORT:
        try:
            probe = Dataset(name=name, term="short", to_univariate=False)
            ds = Dataset(name=name, term="short", to_univariate=probe.target_dim > 1)
            PL = ds.prediction_length
            if PL > model.future_len:
                continue
            inputs = list(ds.test_data.input)
            labels = list(ds.test_data.label)
            if max_series_per_ds and len(inputs) > max_series_per_ds:
                idx = np.linspace(0, len(inputs) - 1, max_series_per_ds).astype(int)
                inputs = [inputs[i] for i in idx]
                labels = [labels[i] for i in idx]

            ctxs = []
            for it in inputs:
                t = np.asarray(it["target"], dtype=np.float32).reshape(-1)
                p = t[-ctx_len:]
                if len(p) < ctx_len:
                    p = np.concatenate([np.full(ctx_len - len(p), np.nan, dtype=np.float32), p])
                ctxs.append(p)
            ctx_arr = np.stack(ctxs, axis=0)

            fcs = []
            for i in range(0, len(ctx_arr), batch_size):
                preds = predict_univariate_batch(model, ctx_arr[i : i + batch_size], PL, device)
                for j in range(preds.shape[0]):
                    it = inputs[i + j]
                    t_len = np.asarray(it["target"]).shape[-1]
                    fcs.append(
                        QuantileForecast(
                            forecast_arrays=preds[j],
                            forecast_keys=q_keys,
                            start_date=it["start"] + t_len,
                            item_id=it.get("item_id"),
                        )
                    )
            td = SimpleNamespace(input=inputs, label=labels)
            res = evaluate_forecasts(
                fcs,
                test_data=td,
                metrics=metric,
                axis=None,
                mask_invalid_label=True,
                allow_nan_forecast=False,
                seasonality=get_seasonality(ds.freq),
            )
            wql = float(res["mean_weighted_sum_quantile_loss"].iloc[0])
            c2w = _c2_lookup(name)
            rows.append({"dataset": name, "horizon": PL, "wql": wql, "chronos2_wql": c2w})
        except Exception as exc:
            rows.append({"dataset": name, "error": f"{type(exc).__name__}: {str(exc)[:80]}"})

    valid = [r for r in rows if "wql" in r]
    ratios = [r["wql"] / r["chronos2_wql"] for r in valid if r.get("chronos2_wql")]
    return {
        "n_datasets": len(valid),
        "wql_mean": float(np.mean([r["wql"] for r in valid])) if valid else float("nan"),
        "geomean_ratio_vs_chronos2": float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan"),
        "wins_vs_chronos2": int(sum(1 for r in ratios if r < 1.0)),
        "per_dataset": rows,
    }


def _numeric_seq(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "biufc":
        arr = np.asarray([float(zlib.crc32(str(v).encode()) % 100) for v in arr], dtype=np.float32)
    else:
        arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    idx = np.where(finite, np.arange(arr.size), 0)
    np.maximum.accumulate(idx, out=idx)
    arr = arr[idx]
    if not np.isfinite(arr[0]):
        first = int(np.flatnonzero(np.isfinite(arr))[0])
        arr[:first] = arr[first]
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def _forecast_item_mv(
    model: TiRex2,
    targets: np.ndarray,
    horizon: int,
    past_cov: np.ndarray | None,
    known_cov: np.ndarray | None,
    device: torch.device,
) -> np.ndarray:
    """Native multivariate + covariate autoregressive rollout in chunks of ``model.future_len``."""
    ctx_len = model.context_len
    H_model = model.future_len
    P = model.output_patch_size
    V_t = targets.shape[0]

    cur = torch.from_numpy(targets).to(device=device, dtype=torch.float32)  # [V_t, T]
    init_len = cur.shape[-1]
    p_cov = torch.from_numpy(past_cov).to(device=device, dtype=torch.float32) if past_cov is not None else None
    k_cov = torch.from_numpy(known_cov).to(device=device, dtype=torch.float32) if known_cov is not None else None

    chunks = []
    generated = 0
    while generated < horizon:
        chunk = min(H_model, horizon - generated)
        ctx = cur[..., -ctx_len:]
        c_len = ctx.shape[-1]
        global_end = init_len + generated
        start = max(0, global_end - c_len)
        lpad = ctx_len - c_len
        if lpad > 0:
            ctx = torch.nn.functional.pad(ctx, (lpad, 0), value=float("nan"))

        rows = [torch.cat([ctx, torch.full((V_t, H_model), float("nan"), device=device)], dim=-1)]
        if p_cov is not None and p_cov.shape[0] > 0:
            pc_win = p_cov[..., start : min(global_end, p_cov.shape[-1])]
            if pc_win.shape[-1] < c_len:
                pc_win = torch.nn.functional.pad(pc_win, (0, c_len - pc_win.shape[-1]), value=float("nan"))
            if lpad > 0:
                pc_win = torch.nn.functional.pad(pc_win, (lpad, 0), value=float("nan"))
            rows.append(torch.cat([pc_win, torch.full((pc_win.shape[0], H_model), float("nan"), device=device)], dim=-1))

        if k_cov is not None and k_cov.shape[0] > 0:
            kc_win = k_cov[..., start : min(global_end + H_model, k_cov.shape[-1])]
            if lpad > 0:
                kc_win = torch.nn.functional.pad(kc_win, (lpad, 0), value=float("nan"))
            if kc_win.shape[-1] < ctx_len + H_model:
                kc_win = torch.nn.functional.pad(
                    kc_win, (0, ctx_len + H_model - kc_win.shape[-1]), value=float("nan")
                )
            rows.append(kc_win[..., : ctx_len + H_model])

        x_all = torch.cat(rows, dim=0)
        V_tot = x_all.shape[0]
        tmask = torch.zeros(V_tot, dtype=torch.bool, device=device)
        tmask[:V_t] = True
        gvec = torch.zeros(V_tot, dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model({"x": x_all, "group_vector": gvec, "target_mask": tmask})
        pred = pred[:V_t, :, :-P][:, :, -H_model:][:, :, :chunk].float().sort(dim=1).values

        if not torch.isfinite(pred).all():
            last_v = cur[..., -1:].unsqueeze(1).expand_as(pred)
            last_v = torch.nan_to_num(last_v, nan=0.0)
            pred = torch.where(torch.isfinite(pred), pred, last_v)

        chunks.append(pred)
        cur = torch.cat([cur, pred[:, len(QUANTILES) // 2]], dim=-1)
        generated += chunk

    return torch.cat(chunks, dim=-1).cpu().numpy()  # [V_t, Q, horizon]


def eval_fev_mini(
    model: TiRex2,
    backbone_name: str,
    device: torch.device,
    num_tasks: int = 6,
) -> dict[str, Any]:
    """Evaluate native multivariate + covariate forecasting on fev-bench-mini (offline)."""
    import datasets
    import fev

    tasks_yaml = REFERENCES_ROOT / "fev" / "benchmarks" / "fev_bench" / "tasks_mini.yaml"
    if not tasks_yaml.exists():
        return {"skipped": f"Missing {tasks_yaml}"}

    bench = fev.Benchmark.from_yaml(str(tasks_yaml))
    summaries = []
    t_total = 0.0
    for task in bench.tasks[:num_tasks]:
        preds_per_win = []
        t0 = time.perf_counter()
        for win in task.iter_windows():
            past_ds, fut_ds = win.get_input_data()
            by_target: dict[str, dict[str, list]] = {
                col: {"predictions": [], **{str(q): [] for q in QUANTILES}} for col in task.target_columns
            }
            for idx in range(len(past_ds)):
                p_row = past_ds[idx]
                f_row = fut_ds[idx]
                targets = np.stack([_numeric_seq(p_row[col]) for col in task.target_columns], axis=0)
                past_cov = (
                    np.stack([_numeric_seq(p_row[col]) for col in task.past_dynamic_columns], axis=0)
                    if task.past_dynamic_columns
                    else None
                )
                known_cov = None
                if task.known_dynamic_columns:
                    k_rows = []
                    for col in task.known_dynamic_columns:
                        k_rows.append(np.concatenate([_numeric_seq(p_row[col]), _numeric_seq(f_row[col])]))
                    known_cov = np.stack(k_rows, axis=0)

                fc = _forecast_item_mv(model, targets, win.horizon, past_cov, known_cov, device)
                for t_i, col in enumerate(task.target_columns):
                    by_target[col]["predictions"].append(fc[t_i, len(QUANTILES) // 2].tolist())
                    for q_i, q in enumerate(QUANTILES):
                        by_target[col][str(q)].append(fc[t_i, q_i].tolist())
            preds_per_win.append(
                datasets.DatasetDict({col: datasets.Dataset.from_dict(vals) for col, vals in by_target.items()})
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        t_total += dt
        summ = task.evaluation_summary(
            preds_per_win,
            model_name=f"tirex2-{backbone_name}",
            training_time_s=0.0,
            inference_time_s=dt,
            trained_on_this_dataset=False,
        )
        summaries.append(summ)

    def _avg(key: str) -> float:
        vals = [float(s[key]) for s in summaries if key in s and np.isfinite(float(s[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "n_tasks": len(summaries),
        "SQL": _avg("SQL"),
        "MASE": _avg("MASE"),
        "WAPE": _avg("WAPE"),
        "WQL": _avg("WQL"),
        "inference_seconds": t_total,
        "per_task": [
            {
                "task": s.get("dataset_config"),
                "horizon": s.get("horizon"),
                "SQL": s.get("SQL"),
                "MASE": s.get("MASE"),
                "WQL": s.get("WQL"),
            }
            for s in summaries
        ],
    }


TIME_DEFAULT_DATASETS: list[str] = ["SG_Weather/D", "SG_PM25/H"]


def eval_time_benchmark(
    model: TiRex2,
    backbone_name: str,
    output_dir: Path,
    device: torch.device,
    datasets_list: list[str] | None = None,
    storage_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate native multivariate forecasting via ../TIME (timebench) on local TIME datasets."""
    _install_pandas3_compat()
    from gluonts.time_feature import get_seasonality
    from timebench.evaluation.data import Dataset, get_dataset_settings, load_dataset_config
    from timebench.evaluation.saver import save_window_predictions
    from timebench.evaluation.utils import get_available_terms

    storage = storage_path or Path(os.environ.get("TIME_DATASET", str(PROJECT_ROOT / "data_cache" / "TIME_dataset")))
    ds_names = datasets_list or TIME_DEFAULT_DATASETS
    available = [d for d in ds_names if (storage / d).exists()]
    if not available:
        return {"skipped": f"No TIME datasets found under {storage}"}

    config = load_dataset_config(None)
    per_task = []
    crps_vals, mase_vals = [], []
    total_infer_s = 0.0

    for ds_name in available:
        terms = get_available_terms(ds_name, config)
        for term in terms:
            settings = get_dataset_settings(ds_name, term, config)
            ds = Dataset(
                name=ds_name,
                term=term,
                to_univariate=False,
                prediction_length=settings["prediction_length"],
                test_length=settings["test_length"],
                val_length=settings.get("val_length", 0),
                storage_path=storage,
            )
            inputs = list(ds.test_data.input)
            preds = []
            t0 = time.perf_counter()
            for item in inputs:
                target = np.asarray(item["target"], dtype=np.float32).copy()
                if target.ndim == 1:
                    target = target[None]
                target = target[..., -model.context_len :]
                # _forecast_item_mv returns [V_t, Q, H]; TIME expects [1, Q, V_t, H]
                fc = _forecast_item_mv(model, target, ds.prediction_length, None, None, device)
                preds.append(fc.transpose(1, 0, 2)[None])
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            total_infer_s += dt
            seasonality = get_seasonality(ds.freq) or 1
            save_window_predictions(
                dataset=ds,
                fc_quantiles=np.concatenate(preds, axis=0),
                ds_config=f"{ds_name}/{term}",
                output_base_dir=str(output_dir),
                seasonality=seasonality,
                model_hyperparams={
                    "model": f"tirex2-{backbone_name}",
                    "context_length_limit": model.context_len,
                    "inference_seconds": dt,
                    "quantile_levels": list(QUANTILES),
                },
                quantile_levels=list(QUANTILES),
            )
            metrics_npz = np.load(output_dir / f"{ds_name}/{term}" / "metrics.npz")
            crps_key = next((k for k in metrics_npz.files if "crps" in k.lower() or "quantile" in k.lower()), None)
            mase_key = next((k for k in metrics_npz.files if "mase" in k.lower()), None)
            crps = float(np.nanmean(metrics_npz[crps_key])) if crps_key else float("nan")
            mase = float(np.nanmean(metrics_npz[mase_key])) if mase_key else float("nan")
            if np.isfinite(crps):
                crps_vals.append(crps)
            if np.isfinite(mase):
                mase_vals.append(mase)
            per_task.append(
                {
                    "dataset": ds_name,
                    "term": term,
                    "variates": ds.target_dim,
                    "horizon": ds.prediction_length,
                    "crps": crps,
                    "mase": mase,
                    "inference_seconds": dt,
                }
            )

    return {
        "n_tasks": len(per_task),
        "crps_mean": float(np.mean(crps_vals)) if crps_vals else float("nan"),
        "mase_mean": float(np.mean(mase_vals)) if mase_vals else float("nan"),
        "inference_seconds": total_infer_s,
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained TiRex-2 FLA ablation checkpoints.")
    parser.add_argument("--ablation-dir", type=Path, default=TIREX2_ROOT / "output" / "fla_ablation")
    parser.add_argument("--backbones", nargs="+", default=["xlstm", "gdn", "kda", "gla", "hgrn2"])
    parser.add_argument("--checkpoint-tag", choices=("best", "final"), default="best")
    parser.add_argument("--skip-broad-gift", action="store_true")
    parser.add_argument("--skip-fev", action="store_true")
    parser.add_argument("--skip-time", action="store_true")
    parser.add_argument("--fev-tasks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_suites: dict[tuple[int, int], list[dict[str, Any]]] = {}

    results: dict[str, Any] = {}
    out_path = args.ablation_dir / f"ablation_eval_{args.checkpoint_tag}.json"
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text())
        except Exception:
            results = {}

    for backbone in args.backbones:
        ckpt_dir = args.ablation_dir / backbone / args.checkpoint_tag
        if not ckpt_dir.exists():
            print(f"[{backbone}] Skipping (missing {ckpt_dir})", flush=True)
            continue
        print(f"\n=== Evaluating [{backbone}] ({ckpt_dir}) ===", flush=True)
        fm = load_model(ckpt_dir, device=device.type, cuda_graphs=False)
        model = fm.model.eval()
        shape_key = (int(model.context_len), int(model.future_len))
        if shape_key not in val_suites:
            print(
                f"Building held-out synthetic validation suite (C={shape_key[0]}, H={shape_key[1]})...",
                flush=True,
            )
            val_suites[shape_key] = build_validation_suite(
                context_len=shape_key[0],
                future_len=shape_key[1],
                batch_size=16,
                seed=args.seed + 999_001,
                batches_per_cell=2,
            )
        val_suite = val_suites[shape_key]

        syn_val = evaluate_validation_suite(model, val_suite, device)
        cov_diag = covariate_sensitivity_diagnostic(model, val_suite, device)
        print(
            f"  Synthetic val: asinh={syn_val['val_pinball_asinh']:.4f}, z={syn_val['val_pinball_zscore']:.4f} | "
            f"cov gain={cov_diag['cov_gain_pct']:+.2f}%",
            flush=True,
        )

        gift_short = eval_gift_short_mix(model, device)
        print(
            f"  GIFT-Short-5:  CRPS={gift_short['crps_mean']:.4f}, MASE={gift_short['mase_mean']:.4f}, "
            f"speed={gift_short['forecast_values_per_second']:.0f} val/s",
            flush=True,
        )

        gift_broad = None
        if not args.skip_broad_gift:
            gift_broad = eval_gift_broad_short(model, device)
            print(
                f"  GIFT-Broad-30: WQL={gift_broad['wql_mean']:.4f}, "
                f"geomean(vs C2)={gift_broad['geomean_ratio_vs_chronos2']:.3f}, "
                f"wins={gift_broad['wins_vs_chronos2']}/{gift_broad['n_datasets']}",
                flush=True,
            )

        fev_res = None
        if not args.skip_fev:
            try:
                fev_res = eval_fev_mini(model, backbone, device, num_tasks=args.fev_tasks)
                if "SQL" in fev_res:
                    print(
                        f"  fev-mini-{fev_res['n_tasks']}:   SQL={fev_res['SQL']:.4f}, "
                        f"MASE={fev_res['MASE']:.4f}, WQL={fev_res['WQL']:.4f} ({fev_res['inference_seconds']:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                fev_res = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  fev-mini FAILED: {fev_res['error']}", flush=True)

        time_res = None
        if not args.skip_time:
            try:
                time_res = eval_time_benchmark(
                    model, backbone, args.ablation_dir / backbone / f"time_{args.checkpoint_tag}", device
                )
                if "crps_mean" in time_res:
                    print(
                        f"  TIME-{time_res['n_tasks']}:        CRPS={time_res['crps_mean']:.4f}, "
                        f"MASE={time_res['mase_mean']:.4f} ({time_res['inference_seconds']:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                time_res = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  TIME FAILED: {time_res['error']}", flush=True)

        results[backbone] = {
            "synthetic_val": syn_val,
            "covariate_diagnostic": cov_diag,
            "gift_short_5": gift_short,
            "gift_broad_30": gift_broad,
            "fev_mini": fev_res,
            "time": time_res,
        }
        out_path.write_text(json.dumps(results, indent=2, default=str))

        del fm, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n=== EVALUATION SUMMARY ===", flush=True)
    header = (
        f"{'Backbone':8s} | {'SynAsinh':>8s} | {'CovGain%':>8s} | {'GIFT5 CRPS':>10s} | "
        f"{'GIFT30 WQL':>10s} | {'FEV SQL':>8s} | {'TIME CRPS':>9s} | {'TIME MASE':>9s} | {'Val/s':>8s}"
    )
    print(header)
    print("-" * len(header))
    for b, r in results.items():
        g30 = r["gift_broad_30"]["wql_mean"] if r["gift_broad_30"] else float("nan")
        fev_sql = r["fev_mini"]["SQL"] if r["fev_mini"] and "SQL" in r["fev_mini"] else float("nan")
        t_crps = r["time"]["crps_mean"] if r["time"] and "crps_mean" in r["time"] else float("nan")
        t_mase = r["time"]["mase_mean"] if r["time"] and "mase_mean" in r["time"] else float("nan")
        print(
            f"{b:8s} | {r['synthetic_val']['val_pinball_asinh']:8.4f} | "
            f"{r['covariate_diagnostic']['cov_gain_pct']:+7.2f}% | "
            f"{r['gift_short_5']['crps_mean']:10.4f} | "
            f"{g30:10.4f} | {fev_sql:8.4f} | {t_crps:9.4f} | {t_mase:9.4f} | "
            f"{r['gift_short_5']['forecast_values_per_second']:8.0f}"
        )


if __name__ == "__main__":
    main()
