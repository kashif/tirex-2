"""Deterministic multi-source synthetic task stream for TiRex-2 FLA ablations.

Combines six complementary synthetic families across all four TiRex-2 task profiles
(univariate, univariate+covariates, multivariate, multivariate+covariates):

  1. kernelsynth        : exact GP kernel bank (prebuilt 65k pool) + causal multivariatizer
  2. cauker             : GP-kernel causal DAG SCM tasks (prebuilt 8k multivariate+cov pool)
  3. cauker_v2          : online 10-family TabbyTSFM multi-base causal DAG (CauKer_V2.py)
  4. sarsim0            : online SARIMA-2 + heavy-tailed noisers + correlated covariates
  5. enrich             : failure-mode regimes (intermittent, bursty, breaks, waves) + multivariatizer
  6. reverso_tsi_spikes : online Reverso/TinyCast trapezoid spike trains & TSI + multivariatizer

Every batch index ``i`` is seeded from ``SeedSequence([seed, i])``, so every model in
an ablation sees the exact same deterministic sequence of batches in the exact same order.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

TIREX2_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_ROOT = TIREX2_ROOT.parent
PROJECT_ROOT = REFERENCES_ROOT.parent

for _p in (
    REFERENCES_ROOT / "sarsim0",
    REFERENCES_ROOT / "CauKer",
    REFERENCES_ROOT / "tinycast",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_RICH_POOL = REFERENCES_ROOT / "sw-tsfm" / "experiments" / "data" / "rich_synthetic_2096_large"
DEFAULT_ENRICH_DIR = PROJECT_ROOT / "data_cache" / "pools"
DEFAULT_REAL_DIR = PROJECT_ROOT / "data_cache" / "real_pretrain_v1"

SOURCES: tuple[str, ...] = (
    "kernelsynth",
    "cauker",
    "cauker_v2",
    "sarsim0",
    "enrich",
    "reverso_tsi_spikes",
)
DEFAULT_SOURCE_WEIGHTS: tuple[float, ...] = (0.20, 0.15, 0.25, 0.20, 0.10, 0.10)

# (name, n_targets, n_past_covariates, n_future_covariates, sampling_weight)
PROFILES: tuple[tuple[str, int, int, int, float], ...] = (
    ("univariate", 1, 0, 0, 0.35),
    ("univariate_covariates", 1, 1, 2, 0.20),
    ("multivariate", 3, 0, 0, 0.25),
    ("multivariate_covariates", 3, 1, 2, 0.20),
)


@dataclass
class SyntheticBatch:
    past_target: torch.Tensor  # [B, V_t, context_len]
    future_target: torch.Tensor  # [B, V_t, future_len]
    past_covariates: torch.Tensor | None  # [B, V_p, context_len]
    future_covariates: torch.Tensor | None  # [B, V_f, context_len + future_len]
    source: str
    profile: str


_POOL_CACHE: dict[str, dict[str, np.ndarray]] = {}
_ENRICH_CACHE: dict[tuple[str, str], list[np.ndarray]] = {}


def _load_rich_pool(path: str) -> dict[str, np.ndarray]:
    if path not in _POOL_CACHE:
        loc = Path(path)
        _POOL_CACHE[path] = {
            key: np.load(loc / f"{key}.npy", mmap_mode="r")
            for key in ("kernelsynth", "cauker_target", "cauker_past", "cauker_future")
        }
    return _POOL_CACHE[path]


def _load_enrich_pools(enrich_dir: str, min_len: int = 2048) -> list[np.ndarray]:
    tag = "L4096" if min_len > 2048 else "L2048"
    key = (enrich_dir, tag)
    if key not in _ENRICH_CACHE:
        loc = Path(enrich_dir)
        pools = []
        for stem in ("enrich_intermittent", "enrich_bursty", "enrich_breaks", "enrich_waves"):
            p = loc / f"{stem}_{tag}.npy"
            if not p.exists() and tag == "L4096":
                p = loc / f"{stem}_L2048.npy"
            if p.exists():
                pools.append(np.load(p, mmap_mode="r"))
        if not pools:
            raise FileNotFoundError(f"No enrich_*_{tag}.npy pools found in {loc}")
        _ENRICH_CACHE[key] = pools
    return _ENRICH_CACHE[key]


def _affine(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standardize and apply random level/amplitude scaling, preventing degenerate series."""
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0, copy=True).astype(np.float32)
    if values.size == 0:
        return values
    mean = values.mean(axis=-1, keepdims=True)
    std = values.std(axis=-1, keepdims=True)
    # Replace constant series with gentle linear + noise fallback so scaler never divides by ~0
    degenerate = std < 1e-5
    if np.any(degenerate):
        t = np.linspace(-1.0, 1.0, values.shape[-1], dtype=np.float32)
        fallback = t + 0.1 * rng.standard_normal(values.shape).astype(np.float32)
        values = np.where(degenerate, fallback, values)
        mean = values.mean(axis=-1, keepdims=True)
        std = values.std(axis=-1, keepdims=True)
    values = (values - mean) / np.maximum(std, 1e-4)
    values = np.clip(values, -15.0, 15.0)
    amp = np.exp(rng.uniform(-1.5, 2.5, size=(*values.shape[:-1], 1))).astype(np.float32)
    level = (rng.normal(0.0, 2.0, size=(*values.shape[:-1], 1)) * amp).astype(np.float32)
    return (level + amp * values).astype(np.float32)


def _random_crop(arr: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Slice a random contiguous window of ``length`` along the last axis."""
    full_len = arr.shape[-1]
    if full_len == length:
        return np.asarray(arr, dtype=np.float32)
    if full_len < length:
        pad = length - full_len
        return np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(pad, 0)], mode="reflect").astype(np.float32)
    start = int(rng.integers(0, full_len - length + 1))
    return np.asarray(arr[..., start : start + length], dtype=np.float32)


def _multivariatize(
    base: np.ndarray,
    n_targets: int,
    n_past: int,
    n_future: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronos-2-style multivariatizer: shared factors + lagged past/known-future drivers.

    ``base`` has shape ``[B, n_targets + n_past + n_future, L]``.
    """
    base = _affine(base, rng)
    B = base.shape[0]
    targets = base[:, :n_targets].copy()
    past = base[:, n_targets : n_targets + n_past].copy()
    future = base[:, n_targets + n_past :].copy()

    if n_targets > 1 or n_past > 0 or n_future > 0:
        for b in range(B):
            shared = base[b, 0]
            for v in range(n_targets):
                y = 0.65 * targets[b, v]
                if n_targets > 1:
                    y = y + 0.20 * np.roll(shared, v + 1)
                if n_future:
                    y = y + 0.28 * np.tanh(future[b, v % n_future])
                    y = y + 0.15 * np.roll(future[b, (v + 1) % n_future], 8 + 3 * v)
                if n_past:
                    y = y + 0.15 * np.roll(past[b, v % n_past], 12 + v)
                targets[b, v] = y
        targets = _affine(targets, rng)
    return targets, past, future


def _kernelsynth_task(
    pool: dict[str, np.ndarray],
    batch_size: int,
    length: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = pool["kernelsynth"]
    total = n_targets + n_past + n_future
    idx = rng.integers(0, len(data), size=(batch_size, total))
    raw = _random_crop(data[idx], length, rng)
    return _multivariatize(raw, n_targets, n_past, n_future, rng)


def _cauker_task(
    pool: dict[str, np.ndarray],
    batch_size: int,
    length: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = rng.integers(0, len(pool["cauker_target"]), size=batch_size)
    full_len = pool["cauker_target"].shape[-1]
    start = int(rng.integers(0, max(1, full_len - length + 1))) if full_len > length else 0
    end = start + min(full_len, length)

    def _fit(arr: np.ndarray) -> np.ndarray:
        if arr.shape[-1] == length:
            return arr
        pad = length - arr.shape[-1]
        return np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(pad, 0)], mode="reflect").astype(np.float32)

    target = _fit(np.asarray(pool["cauker_target"][idx, :n_targets, start:end], dtype=np.float32))
    past = (
        _fit(np.asarray(pool["cauker_past"][idx, :n_past, start:end], dtype=np.float32))
        if n_past
        else np.empty((batch_size, 0, length), dtype=np.float32)
    )
    future = (
        _fit(np.asarray(pool["cauker_future"][idx, :n_future, start:end], dtype=np.float32))
        if n_future
        else np.empty((batch_size, 0, length), dtype=np.float32)
    )
    return _affine(target, rng), _affine(past, rng), _affine(future, rng)


def _cauker_v2_task(
    batch_size: int,
    context: int,
    horizon: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    seed: int,
    examples_per_scm: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from CauKer_V2 import generate_multiple_chronos2_cauker_v2_inputs

    length = context + horizon
    num_systems = (batch_size + examples_per_scm - 1) // examples_per_scm
    rows = generate_multiple_chronos2_cauker_v2_inputs(
        num_samples=num_systems,
        context_length=context,
        prediction_length=horizon,
        n_targets=n_targets,
        n_past_covariates=n_past,
        n_future_covariates=n_future,
        latent_dim=9,
        n_channels=9,
        max_parents=2,
        seed=seed,
    )
    targets, past_rows, future_rows = [], [], []
    for sys_i, row in enumerate(rows):
        base_target = np.atleast_2d(row["target"])
        past_map = row.get("past_covariates", {})
        future_map = row.get("future_covariates", {})
        future_names = sorted(future_map)
        past_names = sorted(set(past_map) - set(future_names))
        base_past = (
            np.stack([past_map[k] for k in past_names])
            if past_names
            else np.empty((0, length), dtype=np.float32)
        )
        base_future = (
            np.stack([past_map[k] for k in future_names])
            if future_names
            else np.empty((0, length), dtype=np.float32)
        )
        for rep in range(examples_per_scm):
            if len(targets) == batch_size:
                break
            rep_rng = np.random.default_rng(np.random.SeedSequence([seed, sys_i, rep, 0xCA02]))
            targets.append(_affine(base_target[None], rep_rng)[0])
            past_rows.append(_affine(base_past[None], rep_rng)[0] if n_past else base_past.copy())
            future_rows.append(_affine(base_future[None], rep_rng)[0] if n_future else base_future.copy())
    return (
        np.asarray(targets, dtype=np.float32),
        np.asarray(past_rows, dtype=np.float32),
        np.asarray(future_rows, dtype=np.float32),
    )


def _sarsim0_task(
    batch_size: int,
    context: int,
    horizon: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sarsim0 import SarSimConfig
    from sarsim0.covariates import generate_with_covariates

    length = context + horizon
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = SarSimConfig(
        series_length=length,
        context_window=context,
        prediction_window=horizon,
        burn_in=200,
        pad_max=0,
        multivariate_prob=1.0 if n_targets > 1 else 0.0,
        with_covariates_prob=1.0 if (n_past + n_future) > 0 else 0.0,
    )
    rows = generate_with_covariates(
        batch_size, context, horizon, n_targets, n_past, n_future, cfg, gen
    )
    rng = np.random.default_rng(seed ^ 0x5A15)
    targets, past_rows, future_rows = [], [], []
    for row in rows:
        targets.append(np.atleast_2d(row["target"])[:n_targets, :length])
        past_map = row.get("past_covariates", {})
        future_map = row.get("future_covariates", {})
        future_names = sorted(future_map)
        past_names = sorted(set(past_map) - set(future_names))
        past_rows.append(
            np.stack([np.asarray(past_map[k], dtype=np.float32)[:length] for k in past_names])
            if past_names
            else np.empty((0, length), dtype=np.float32)
        )
        future_rows.append(
            np.stack([np.asarray(past_map[k], dtype=np.float32)[:length] for k in future_names])
            if future_names
            else np.empty((0, length), dtype=np.float32)
        )
    return (
        _affine(np.asarray(targets, dtype=np.float32), rng),
        _affine(np.asarray(past_rows, dtype=np.float32), rng),
        _affine(np.asarray(future_rows, dtype=np.float32), rng),
    )


def _enrich_task(
    enrich_pools: list[np.ndarray],
    batch_size: int,
    length: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Failure-mode enrichment: intermittent, bursty, structural breaks, epidemic waves."""
    total = n_targets + n_past + n_future
    base = np.empty((batch_size, total, length), dtype=np.float32)
    for b in range(batch_size):
        pool = enrich_pools[int(rng.integers(len(enrich_pools)))]
        idx = rng.integers(0, len(pool), size=total)
        base[b] = _random_crop(pool[idx], length, rng)
    return _multivariatize(base, n_targets, n_past, n_future, rng)


def _reverso_tsi_spikes_task(
    batch_size: int,
    length: int,
    n_targets: int,
    n_past: int,
    n_future: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Online Reverso/TinyCast trapezoid spike trains and trend-seasonal-impulse (TSI)."""
    from tinycast.synth import generate_spikes, generate_tsi

    total = n_targets + n_past + n_future
    n_series = batch_size * total
    n_spikes = n_series // 2
    n_tsi = n_series - n_spikes
    parts = []
    if n_spikes > 0:
        parts.append(generate_spikes(n_spikes, length, np.random.default_rng(int(rng.integers(2**31)))))
    if n_tsi > 0:
        parts.append(generate_tsi(n_tsi, length, np.random.default_rng(int(rng.integers(2**31)))))
    raw = np.concatenate(parts, axis=0)
    rng.shuffle(raw, axis=0)
    raw = raw.reshape(batch_size, total, length)
    return _multivariatize(raw, n_targets, n_past, n_future, rng)


def _batch_spec(
    seed: int,
    index: int,
    source_weights: tuple[float, ...],
    real_prob: float = 0.0,
) -> tuple[str, tuple[str, int, int, int], int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    if real_prob > 0.0 and float(rng.random()) < real_prob:
        source = "real_mix"
    else:
        sw = np.asarray(source_weights, dtype=np.float64)
        sw = sw / sw.sum()
        source = str(rng.choice(SOURCES, p=sw))
    pw = np.asarray([p[4] for p in PROFILES], dtype=np.float64)
    pw = pw / pw.sum()
    p_idx = int(rng.choice(len(PROFILES), p=pw))
    p = PROFILES[p_idx]
    return source, (p[0], p[1], p[2], p[3]), int(rng.integers(2**31))


_REAL_CACHE: dict[str, dict[str, np.ndarray]] = {}
_REAL_VALID_IDX: dict[tuple[str, str, int], np.ndarray] = {}


def _valid_real_indices(real_data_dir: str, key: str, arr: np.ndarray, context: int, horizon: int) -> np.ndarray:
    """Return indices of rows with >= 64 finite context steps and finite future targets."""
    ck = (real_data_dir, key, context)
    if ck in _REAL_VALID_IDX:
        return _REAL_VALID_IDX[ck]
    length = context + horizon
    L = arr.shape[-1]
    if L >= length:
        ctx = arr[..., L - length : L - horizon]
        fut = arr[..., L - horizon :]
    else:
        # Left-NaN-padded: only tail L entries are populated, last `horizon` go to future
        n_ctx = max(0, L - horizon)
        ctx = arr[..., :n_ctx]
        fut = arr[..., n_ctx:]
    if ctx.shape[-1] < 64:
        valid = np.empty((0,), dtype=np.int64)
    else:
        ctx_fin = np.isfinite(ctx).sum(axis=-1)
        fut_fin = np.isfinite(fut).sum(axis=-1)
        if ctx_fin.ndim > 1:
            ok = (ctx_fin.min(axis=-1) >= 64) & (fut_fin.min(axis=-1) >= 1)
        else:
            ok = (ctx_fin >= 64) & (fut_fin >= 1)
        valid = np.flatnonzero(ok).astype(np.int64)
    _REAL_VALID_IDX[ck] = valid
    return valid


def _sample_valid_indices(
    real_data_dir: str, key: str, arr: np.ndarray, context: int, horizon: int, batch_size: int, rng: np.random.Generator
) -> np.ndarray:
    valid = _valid_real_indices(real_data_dir, key, arr, context, horizon)
    if valid.size == 0:
        return rng.integers(0, arr.shape[0], size=batch_size)
    return valid[rng.integers(0, valid.size, size=batch_size)]


def _load_real_pools(real_data_dir: str) -> dict[str, np.ndarray]:
    if real_data_dir in _REAL_CACHE:
        return _REAL_CACHE[real_data_dir]
    root = Path(real_data_dir)
    pools: dict[str, np.ndarray] = {}
    for key, fname in [
        ("gifteval_uni", "gifteval_uni.npy"),
        ("gifteval_mv", "gifteval_mv.npy"),
        ("chronos_uni", "chronos_uni.npy"),
        ("quito_mv", "quito_mv.npy"),
        ("fr_uni_target", "fr_uni_target.npy"),
        ("fr_uni_past_cov", "fr_uni_past_cov.npy"),
        ("fr_uni_fut_cov", "fr_uni_fut_cov.npy"),
        ("fr_mv_target", "fr_mv_target.npy"),
        ("fr_mv_fut_cov", "fr_mv_fut_cov.npy"),
    ]:
        p = root / fname
        if p.exists():
            arr = np.load(p, mmap_mode="r")
            if arr.shape[0] > 0:
                pools[key] = arr
    fr_path = root / "freshretail_cov.npz"
    if "fr_uni_target" not in pools and fr_path.exists():
        z = np.load(fr_path)
        for k in z.files:
            if z[k].shape[0] > 0:
                pools[f"fr_{k}"] = z[k]
    if not pools:
        raise FileNotFoundError(f"No real pretrain pools found under {root}")
    _REAL_CACHE[real_data_dir] = pools
    return pools


def _maybe_truncate_context(arr: np.ndarray, context: int, rng: np.random.Generator, prob: float = 0.25) -> np.ndarray:
    """Randomly left-NaN-mask context for a subset of batch elements to simulate short real series."""
    if rng.random() >= prob:
        return arr
    out = arr.copy()
    B = out.shape[0]
    for b in range(B):
        if rng.random() < 0.5:
            keep = int(rng.integers(64, max(65, context // 2)))
            out[b, :, : context - keep] = np.nan
    return out


def _generate_real_batch(
    real_data_dir: str,
    profile: tuple[str, int, int, int],
    batch_size: int,
    context: int,
    horizon: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | str]:
    """Sample a multi-profile real batch from the de-leaked real pretraining cache."""
    pools = _load_real_pools(real_data_dir)
    profile_name, _, _, _ = profile
    length = context + horizon

    def _fit_len(x: np.ndarray) -> np.ndarray:
        if x.shape[-1] == length:
            return x.astype(np.float32, copy=True)
        if x.shape[-1] > length:
            return x[..., -length:].astype(np.float32, copy=True)
        out = np.full(x.shape[:-1] + (length,), np.nan, dtype=np.float32)
        out[..., -x.shape[-1] :] = x
        return out

    if profile_name == "univariate":
        choices = []
        weights = []
        for k, w in [("gifteval_uni", 0.45), ("chronos_uni", 0.35), ("quito_mv", 0.10), ("fr_uni_target", 0.10)]:
            if k in pools:
                choices.append(k)
                weights.append(w)
        weights_arr = np.asarray(weights, dtype=np.float64)
        weights_arr /= weights_arr.sum()
        pick = str(choices[int(rng.choice(len(choices), p=weights_arr))])
        src = pools[pick]
        idx = _sample_valid_indices(real_data_dir, pick, src, context, horizon, batch_size, rng)
        raw = np.asarray(src[idx], dtype=np.float32)
        if pick == "quito_mv":
            ch = rng.integers(0, raw.shape[1], size=batch_size)
            raw = raw[np.arange(batch_size), ch, :][:, None, :]
        elif raw.ndim == 2:
            raw = raw[:, None, :]
        target = _maybe_truncate_context(_fit_len(raw), context, rng, prob=0.25)
        past = np.zeros((batch_size, 0, length), dtype=np.float32)
        future = np.zeros((batch_size, 0, length), dtype=np.float32)
        src_tag = f"real_{pick}"

    elif profile_name == "univariate_covariates":
        use_fr = ("fr_uni_target" in pools) and (rng.random() < 0.65 or ("gifteval_mv" not in pools and "quito_mv" not in pools))
        if use_fr:
            src_t = pools["fr_uni_target"]
            idx = _sample_valid_indices(real_data_dir, "fr_uni_target", src_t, context, horizon, batch_size, rng)
            target = _fit_len(np.asarray(src_t[idx], dtype=np.float32))
            past = _fit_len(np.asarray(pools["fr_uni_past_cov"][idx], dtype=np.float32))
            future = _fit_len(np.asarray(pools["fr_uni_fut_cov"][idx], dtype=np.float32))
            src_tag = "real_freshretail_unicov"
        else:
            pick = "quito_mv" if ("quito_mv" in pools and (rng.random() < 0.5 or "gifteval_mv" not in pools)) else "gifteval_mv"
            src = pools[pick]
            idx = _sample_valid_indices(real_data_dir, pick, src, context, horizon, batch_size, rng)
            raw = _fit_len(np.asarray(src[idx], dtype=np.float32))
            perm = rng.permutation(raw.shape[1])
            raw = raw[:, perm, :]
            target = raw[:, :1, :]
            past = raw[:, 1:2, :]
            future = raw[:, 2:4, :]
            src_tag = f"real_{pick}_unicov"

    elif profile_name == "multivariate":
        choices = [k for k in ("gifteval_mv", "quito_mv") if k in pools]
        pick = str(choices[int(rng.integers(0, len(choices)))])
        src = pools[pick]
        idx = _sample_valid_indices(real_data_dir, pick, src, context, horizon, batch_size, rng)
        raw = _fit_len(np.asarray(src[idx], dtype=np.float32))
        perm = rng.permutation(raw.shape[1])
        target = _maybe_truncate_context(raw[:, perm, :], context, rng, prob=0.15)
        past = np.zeros((batch_size, 0, length), dtype=np.float32)
        future = np.zeros((batch_size, 0, length), dtype=np.float32)
        src_tag = f"real_{pick}"

    else:  # multivariate_covariates
        use_fr = ("fr_mv_target" in pools) and (rng.random() < 0.65 or ("quito_mv" not in pools and "gifteval_mv" not in pools))
        if use_fr:
            src_t = pools["fr_mv_target"]
            idx = _sample_valid_indices(real_data_dir, "fr_mv_target", src_t, context, horizon, batch_size, rng)
            target = _fit_len(np.asarray(src_t[idx], dtype=np.float32))
            past = np.zeros((batch_size, 0, length), dtype=np.float32)
            future = _fit_len(np.asarray(pools["fr_mv_fut_cov"][idx], dtype=np.float32))
            src_tag = "real_freshretail_mvcov"
        else:
            pick = "quito_mv" if "quito_mv" in pools else "gifteval_mv"
            src = pools[pick]
            idx = _sample_valid_indices(real_data_dir, pick, src, context, horizon, batch_size, rng)
            raw = _fit_len(np.asarray(src[idx], dtype=np.float32))
            perm = rng.permutation(raw.shape[1])
            raw = raw[:, perm, :]
            n_t = 3 if raw.shape[1] >= 5 else 2
            target = raw[:, :n_t, :]
            past = raw[:, n_t : n_t + 1, :]
            future = raw[:, n_t + 1 :, :]
            src_tag = f"real_{pick}_mvcov"

    return {
        "past_target": np.ascontiguousarray(target[..., :context], dtype=np.float32),
        "future_target": np.ascontiguousarray(target[..., context : context + horizon], dtype=np.float32),
        "past_covariates": np.ascontiguousarray(past[..., :context], dtype=np.float32),
        "future_covariates": np.ascontiguousarray(future[..., :length], dtype=np.float32),
        "source": src_tag,
        "profile": profile_name,
    }


def generate_one_batch(
    pool_path: str,
    enrich_dir: str,
    source: str,
    profile: tuple[str, int, int, int],
    batch_size: int,
    context: int,
    horizon: int,
    seed: int,
    cauker_v2_examples_per_scm: int = 8,
    real_data_dir: str | None = None,
) -> dict[str, np.ndarray | str]:
    profile_name, n_targets, n_past, n_future = profile
    length = context + horizon
    rng = np.random.default_rng(seed)

    if source == "real_mix":
        if not real_data_dir:
            raise ValueError("real_mix requested but real_data_dir is None")
        return _generate_real_batch(real_data_dir, profile, batch_size, context, horizon, rng)

    if source == "kernelsynth":
        pool = _load_rich_pool(pool_path)
        target, past, future = _kernelsynth_task(pool, batch_size, length, n_targets, n_past, n_future, rng)
    elif source == "cauker":
        pool = _load_rich_pool(pool_path)
        target, past, future = _cauker_task(pool, batch_size, length, n_targets, n_past, n_future, rng)
    elif source == "cauker_v2":
        target, past, future = _cauker_v2_task(
            batch_size, context, horizon, n_targets, n_past, n_future, seed, cauker_v2_examples_per_scm
        )
    elif source == "sarsim0":
        target, past, future = _sarsim0_task(batch_size, context, horizon, n_targets, n_past, n_future, seed)
    elif source == "enrich":
        pools = _load_enrich_pools(enrich_dir, min_len=length)
        target, past, future = _enrich_task(pools, batch_size, length, n_targets, n_past, n_future, rng)
    elif source == "reverso_tsi_spikes":
        target, past, future = _reverso_tsi_spikes_task(batch_size, length, n_targets, n_past, n_future, rng)
    else:
        raise ValueError(f"Unknown synthetic source: {source!r}")

    return {
        "past_target": np.ascontiguousarray(target[..., :context], dtype=np.float32),
        "future_target": np.ascontiguousarray(target[..., context : context + horizon], dtype=np.float32),
        "past_covariates": np.ascontiguousarray(past[..., :context], dtype=np.float32),
        "future_covariates": np.ascontiguousarray(future[..., :length], dtype=np.float32),
        "source": source,
        "profile": profile_name,
    }


def _dict_to_batch(raw: dict[str, np.ndarray | str], device: torch.device) -> SyntheticBatch:
    past_cov = raw["past_covariates"]
    fut_cov = raw["future_covariates"]
    return SyntheticBatch(
        past_target=torch.from_numpy(raw["past_target"]).to(device, non_blocking=True),
        future_target=torch.from_numpy(raw["future_target"]).to(device, non_blocking=True),
        past_covariates=torch.from_numpy(past_cov).to(device, non_blocking=True) if past_cov.shape[1] > 0 else None,
        future_covariates=torch.from_numpy(fut_cov).to(device, non_blocking=True) if fut_cov.shape[1] > 0 else None,
        source=str(raw["source"]),
        profile=str(raw["profile"]),
    )


def _worker_loop(
    tasks: mp.Queue,
    results: mp.Queue,
    stop: mp.Event,
    pool_path: str,
    enrich_dir: str,
    real_data_dir: str | None = None,
) -> None:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    while not stop.is_set():
        try:
            item = tasks.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            return
        index, source, profile, batch_size, context, horizon, seed, examples_per_scm = item
        try:
            batch = generate_one_batch(
                pool_path,
                enrich_dir,
                source,
                profile,
                batch_size,
                context,
                horizon,
                seed,
                examples_per_scm,
                real_data_dir=real_data_dir,
            )
            results.put((index, batch, None))
        except Exception as exc:
            results.put((index, None, repr(exc)))


class SyntheticMixtureLoader:
    """Deterministic multi-worker loader producing identical SyntheticBatch streams per seed."""

    def __init__(
        self,
        context_len: int = 1024,
        future_len: int = 64,
        batch_size: int = 16,
        device: torch.device | str = "cuda",
        seed: int = 20261211,
        start_index: int = 0,
        source_weights: tuple[float, ...] = DEFAULT_SOURCE_WEIGHTS,
        num_workers: int = 4,
        prefetch: int = 16,
        cauker_v2_examples_per_scm: int = 8,
        pool_path: Path = DEFAULT_RICH_POOL,
        enrich_dir: Path = DEFAULT_ENRICH_DIR,
        real_data_dir: Path | None = None,
        real_prob: float = 0.0,
    ) -> None:
        self.context_len = context_len
        self.future_len = future_len
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.seed = seed
        self.start_index = start_index
        self.source_weights = source_weights
        self.num_workers = num_workers
        self.prefetch = max(prefetch, num_workers * 2)
        self.cauker_v2_examples_per_scm = cauker_v2_examples_per_scm
        self.pool_path = str(pool_path)
        self.enrich_dir = str(enrich_dir)
        self.real_data_dir = str(real_data_dir) if real_data_dir is not None else None
        self.real_prob = float(real_prob)

    def __iter__(self):
        if self.num_workers <= 0:
            idx = self.start_index
            while True:
                source, profile, bseed = _batch_spec(self.seed, idx, self.source_weights, real_prob=self.real_prob)
                raw = generate_one_batch(
                    self.pool_path,
                    self.enrich_dir,
                    source,
                    profile,
                    self.batch_size,
                    self.context_len,
                    self.future_len,
                    bseed,
                    self.cauker_v2_examples_per_scm,
                    real_data_dir=self.real_data_dir,
                )
                yield _dict_to_batch(raw, self.device)
                idx += 1
            return

        ctx = mp.get_context("spawn")
        tasks: mp.Queue = ctx.Queue()
        results: mp.Queue = ctx.Queue(maxsize=self.prefetch)
        stop = ctx.Event()
        workers = [
            ctx.Process(
                target=_worker_loop,
                args=(tasks, results, stop, self.pool_path, self.enrich_dir, self.real_data_dir),
                daemon=True,
            )
            for _ in range(self.num_workers)
        ]
        for w in workers:
            w.start()

        next_submit = self.start_index
        next_yield = self.start_index
        pending: dict[int, dict] = {}

        def _submit(i: int) -> None:
            source, profile, bseed = _batch_spec(self.seed, i, self.source_weights, real_prob=self.real_prob)
            tasks.put(
                (
                    i,
                    source,
                    profile,
                    self.batch_size,
                    self.context_len,
                    self.future_len,
                    bseed,
                    self.cauker_v2_examples_per_scm,
                )
            )

        try:
            for _ in range(self.prefetch):
                _submit(next_submit)
                next_submit += 1

            while True:
                while next_yield not in pending:
                    idx, raw, err = results.get()
                    if err is not None:
                        raise RuntimeError(f"Synthetic data worker failed at batch {idx}: {err}")
                    pending[idx] = raw
                raw = pending.pop(next_yield)
                next_yield += 1
                _submit(next_submit)
                next_submit += 1
                yield _dict_to_batch(raw, self.device)
        finally:
            stop.set()
            for _ in workers:
                try:
                    tasks.put_nowait(None)
                except Exception:
                    pass
            for w in workers:
                w.join(timeout=2.0)
                if w.is_alive():
                    w.terminate()


def build_shared_stream(
    num_batches: int,
    context_len: int = 1024,
    future_len: int = 64,
    batch_size: int = 16,
    seed: int = 20261211,
    source_weights: tuple[float, ...] = DEFAULT_SOURCE_WEIGHTS,
    num_workers: int = 12,
    cauker_v2_examples_per_scm: int = 8,
    pool_path: Path = DEFAULT_RICH_POOL,
    enrich_dir: Path = DEFAULT_ENRICH_DIR,
) -> list[dict[str, np.ndarray | str]]:
    """Pre-materialize ``num_batches`` deterministic synthetic batches once in RAM.

    Replaying this list across every backbone guarantees byte-identical training data
    with zero CPU data-generation bottleneck and true GPU throughput measurements.
    """
    ctx = mp.get_context("spawn")
    tasks: mp.Queue = ctx.Queue()
    results: mp.Queue = ctx.Queue(maxsize=max(32, num_workers * 4))
    stop = ctx.Event()
    workers = [
        ctx.Process(
            target=_worker_loop,
            args=(tasks, results, stop, str(pool_path), str(enrich_dir)),
            daemon=True,
        )
        for _ in range(num_workers)
    ]
    for w in workers:
        w.start()

    out: list[dict[str, np.ndarray | str] | None] = [None] * num_batches
    submitted = 0
    received = 0
    inflight_limit = max(32, num_workers * 4)

    def _submit(i: int) -> None:
        source, profile, bseed = _batch_spec(seed, i, source_weights)
        tasks.put(
            (i, source, profile, batch_size, context_len, future_len, bseed, cauker_v2_examples_per_scm)
        )

    try:
        while submitted < min(num_batches, inflight_limit):
            _submit(submitted)
            submitted += 1
        while received < num_batches:
            idx, raw, err = results.get()
            if err is not None:
                raise RuntimeError(f"Shared stream worker failed at batch {idx}: {err}")
            out[idx] = raw
            received += 1
            if submitted < num_batches:
                _submit(submitted)
                submitted += 1
            if received % 1000 == 0 or received == num_batches:
                print(f"  preloaded {received}/{num_batches} synthetic batches...", flush=True)
    finally:
        stop.set()
        for _ in workers:
            try:
                tasks.put_nowait(None)
            except Exception:
                pass
        for w in workers:
            w.join(timeout=2.0)
            if w.is_alive():
                w.terminate()

    return out  # type: ignore[return-value]


def build_validation_suite(
    context_len: int = 1024,
    future_len: int = 64,
    batch_size: int = 16,
    seed: int = 999_001,
    batches_per_cell: int = 2,
    pool_path: Path = DEFAULT_RICH_POOL,
    enrich_dir: Path = DEFAULT_ENRICH_DIR,
) -> list[dict[str, np.ndarray | str]]:
    """Build a fixed, balanced held-out validation suite covering every (source x profile)."""
    suite = []
    idx = 0
    for source in SOURCES:
        for pname, nt, np_, nf, _ in PROFILES:
            for _ in range(batches_per_cell):
                bseed = int(np.random.default_rng(np.random.SeedSequence([seed, idx])).integers(2**31))
                suite.append(
                    generate_one_batch(
                        str(pool_path),
                        str(enrich_dir),
                        source,
                        (pname, nt, np_, nf),
                        batch_size,
                        context_len,
                        future_len,
                        bseed,
                        cauker_v2_examples_per_scm=8,
                    )
                )
                idx += 1
    return suite
