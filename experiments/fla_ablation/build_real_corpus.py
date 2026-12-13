"""Build a strictly de-leaked real time-series pretraining cache (timeh2o-v1 style).

Sources (all explicitly filtered against GIFT-Eval, fev-bench, and TIME):
  1. Salesforce/GiftEvalPretrain  -> univariate + native/panel multivariate windows
  2. autogluon/chronos_datasets   -> diverse daily/hourly/weekly univariate windows
  3. hq-bench/quito-corpus        -> native 5-variate hourly + minute windows
  4. Dingdong-Inc/FreshRetailNet-LT -> real hourly retail target + past & known-future covariates

Outputs compact float32 memmap-ready files in ``--output-dir`` (default:
``/home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v1``) with window length
``L = context_len + future_len = 1088`` (left-NaN-padded for genuine short real series).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

# Strict benchmark exclusion substrings (GIFT-Eval + fev-bench + TIME).
# Any dataset name containing one of these lowercase tokens is refused.
BENCHMARK_BLOCKLIST_SUBSTRINGS: tuple[str, ...] = (
    # GIFT-Eval
    "loop_seattle",
    "m_dense",
    "sz_taxi",
    "bitbrains",
    "bizitobs",
    "car_parts",
    "covid_deaths",
    "electricity_15min",
    "monash_electricity",
    "ett1",
    "ett2",
    "hierarchical_sales",
    "hospital",
    "jena_weather",
    "kdd_cup_2018",
    "m4_",
    "restaurant",
    "saugeenday",
    "solar",
    "temperature_rain",
    "us_births",
    # fev-bench
    "boomlet",
    "ecdc_ili",
    "entsoe",
    "epf_",
    "ercot",
    "favorita",
    "fred_md",
    "fred_qd",
    "gfc12",
    "gfc14",
    "gfc17",
    "gvar",
    "hermes",
    "kdd2022",
    "kdd_cup_2022",
    "m5",
    "proenfo",
    "redset",
    "rohlik",
    "rossmann",
    "tourism",
    "uci_air_quality",
    "uk_covid",
    "us_consumption",
    "walmart",
    "world_co2",
    "world_life",
    # TIME
    "sg_pm25",
    "sg_weather",
    # Extra conservative exclusions
    "residential_pv",
)

# Exact-name exclusions (e.g. generic 'weather' or 'monash_weather')
BENCHMARK_BLOCKLIST_EXACT: set[str] = {"weather", "monash_weather"}

GIFTEVAL_CLEAN_DATASETS: list[str] = [
    # Native multivariate & panel traffic / mobility
    "beijing_air_quality",
    "china_air_quality",
    "PEMS03",
    "PEMS04",
    "PEMS07",
    "PEMS08",
    "BEIJING_SUBWAY_30MIN",
    "SHMETRO",
    "HZMETRO",
    "PEMS_BAY",
    "LOS_LOOP",
    "Q-TRAFFIC",
    "traffic_hourly",
    "traffic_weekly",
    "taxi_30min",
    "uber_tlc_hourly",
    "uber_tlc_daily",
    "pedestrian_counts",
    "rideshare_with_missing",
    # Cloud / cluster telemetry (native MV + past covariates)
    "alibaba_cluster_trace_2018",
    "azure_vm_traces_2017",
    "borg_cluster_data_2011",
    # Energy / smart meters / wind / buildings
    "australian_electricity_demand",
    "bdg-2_bear",
    "bdg-2_fox",
    "bdg-2_panther",
    "bdg-2_rat",
    "buildings_900k",
    "lcl",
    "london_smart_meters_with_missing",
    "residential_load_power",
    "wind_farms_with_missing",
    "wind_power",
    "elecdemand",
    "spain",
    "covid19_energy",
    "bull",
    "cockatoo",
    "hog",
    "ideal",
    "pdb",
    "sceaux",
    "smart",
    # Climate / health / web / finance / classic short series
    "oikolab_weather",
    "subseasonal",
    "subseasonal_precip",
    "era5_2016",
    "era5_2017",
    "era5_2018",
    "cmip6_2005",
    "cmip6_2010",
    "largest_2019",
    "largest_2020",
    "largest_2021",
    "cdc_fluview_ilinet",
    "cdc_fluview_who_nrevss",
    "project_tycho",
    "extended_web_traffic_with_missing",
    "kaggle_web_traffic_weekly",
    "wiki-rolling_nips",
    "bitcoin_with_missing",
    "godaddy",
    "vehicle_trips_with_missing",
    "covid_mobility",
    "nn5_daily_with_missing",
    "nn5_weekly",
    "m1_monthly",
    "m1_quarterly",
    "m1_yearly",
    "monash_m3_monthly",
    "monash_m3_quarterly",
    "monash_m3_yearly",
    "monash_m3_other",
    "cif_2016_12",
    "sunspot_with_missing",
]

CHRONOS_CLEAN_DATASETS: list[str] = [
    "dominick",
    "exchange_rate",
    "mexico_city_bikes",
    "monash_australian_electricity",
    "monash_london_smart_meters",
    "monash_pedestrian_counts",
    "monash_traffic",
    "monash_m1_monthly",
    "monash_m3_monthly",
    "monash_nn5_weekly",
    "taxi_1h",
    "uber_tlc_hourly",
    "ushcn_daily",
    "weatherbench_hourly",
    "weatherbench_daily",
    "weatherbench_weekly",
    "wiki_daily_100k",
    "wind_farms_hourly",
    "wind_farms_daily",
]


def assert_leak_free(name: str) -> None:
    low = name.lower()
    if low in BENCHMARK_BLOCKLIST_EXACT:
        raise ValueError(f"Blocked dataset (exact match): {name}")
    for bad in BENCHMARK_BLOCKLIST_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"Blocked dataset {name!r} matched benchmark pattern {bad!r}")


def _to_1d_float32(arr: Any) -> np.ndarray | None:
    try:
        a = np.asarray(arr, dtype=np.float32)
    except Exception:
        return None
    if a.ndim != 1 or a.size < 96:
        return None
    if np.isfinite(a).mean() < 0.7:
        return None
    return a


def _sample_1d_windows(
    series: np.ndarray,
    total_len: int,
    max_wins: int,
    rng: np.random.Generator,
    min_len: int = 96,
) -> list[np.ndarray]:
    """Extract random windows of length ``total_len``, left-NaN-padding shorter real series."""
    T = series.shape[0]
    if T < min_len:
        return []
    if T <= total_len:
        out = np.full(total_len, np.nan, dtype=np.float32)
        out[-T:] = series
        if np.isfinite(out[-64:]).mean() < 0.5 or np.nanstd(out[:-64]) < 1e-7:
            return []
        return [out]
    n_avail = max(1, (T - total_len) // max(1, total_len // 4) + 1)
    n_take = min(max_wins, n_avail)
    starts = rng.integers(0, T - total_len + 1, size=n_take)
    wins = []
    for s in starts:
        w = series[s : s + total_len].copy()
        if np.isfinite(w[-64:]).mean() >= 0.6 and np.isfinite(w[:-64]).mean() >= 0.6 and np.nanstd(w[:-64]) > 1e-7:
            wins.append(w)
    return wins


def _sample_2d_windows(
    mat: np.ndarray,
    total_len: int,
    target_v: int,
    max_wins: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Extract multivariate windows ``[target_v, total_len]`` from ``mat [V, T]``."""
    V, T = mat.shape
    if V < 2 or T < 128:
        return []
    wins: list[np.ndarray] = []
    n_take = 1 if T <= total_len else min(max_wins, max(1, (T - total_len) // 256 + 1))
    starts = [0] if T <= total_len else rng.integers(0, T - total_len + 1, size=n_take).tolist()
    for s in starts:
        if V >= target_v:
            ch = rng.choice(V, size=target_v, replace=False)
        else:
            extra = rng.choice(V, size=target_v - V, replace=True)
            ch = np.concatenate([np.arange(V), extra])
        if T <= total_len:
            w = np.full((target_v, total_len), np.nan, dtype=np.float32)
            w[:, -T:] = mat[ch, :]
        else:
            w = mat[ch, s : s + total_len].copy()
        if np.isfinite(w[:, -64:]).mean() >= 0.6 and np.isfinite(w[:, :-64]).mean() >= 0.6:
            stds = np.nanstd(w[:, :-64], axis=1)
            if np.all(np.isfinite(stds)) and float(np.median(stds)) > 1e-7:
                wins.append(w)
    return wins


def build_gifteval_pretrain(
    out_dir: Path,
    total_len: int = 1088,
    max_uni_per_ds: int = 2000,
    max_mv_per_ds: int = 1200,
    seed: int = 20261212,
) -> dict[str, Any]:
    uni_path = out_dir / "gifteval_uni.npy"
    mv_path = out_dir / "gifteval_mv.npy"
    if uni_path.exists() and mv_path.exists():
        u = np.load(uni_path, mmap_mode="r")
        m = np.load(mv_path, mmap_mode="r")
        print(f"[GiftEvalPretrain] cached: uni={u.shape}, mv={m.shape}", flush=True)
        return {"uni_shape": list(u.shape), "mv_shape": list(m.shape), "datasets": GIFTEVAL_CLEAN_DATASETS}

    for ds_name in GIFTEVAL_CLEAN_DATASETS:
        assert_leak_free(ds_name)

    rng = np.random.default_rng(seed)
    api = HfApi()
    all_files = api.list_repo_files("Salesforce/GiftEvalPretrain", repo_type="dataset")
    by_ds: dict[str, list[str]] = {}
    for f in all_files:
        if f.endswith(".arrow"):
            top = f.split("/")[0]
            by_ds.setdefault(top, []).append(f)

    uni_wins: list[np.ndarray] = []
    mv_wins: list[np.ndarray] = []
    per_ds_stats: dict[str, dict[str, int]] = {}

    for ds_name in GIFTEVAL_CLEAN_DATASETS:
        files = sorted(by_ds.get(ds_name, []))
        if not files:
            print(f"  [GiftEvalPretrain] skip missing {ds_name}", flush=True)
            continue
        # Cap to 1-2 arrow shards per dataset to keep downloads fast & domain-balanced
        pick_files = files[:2] if len(files) <= 4 else [files[0], files[len(files) // 2]]
        ds_uni: list[np.ndarray] = []
        ds_mv: list[np.ndarray] = []
        panel_1d: list[np.ndarray] = []

        for rf in pick_files:
            try:
                local = hf_hub_download("Salesforce/GiftEvalPretrain", rf, repo_type="dataset")
                with open(local, "rb") as fh:
                    tbl = ipc.open_stream(fh).read_all()
            except Exception as e:
                print(f"  [GiftEvalPretrain] err {rf}: {e}", flush=True)
                continue

            if "target" not in tbl.column_names:
                continue
            targets = tbl["target"]
            n_rows = len(targets)
            row_ids = rng.permutation(n_rows)[: min(n_rows, 1500)]

            for idx in row_ids:
                raw = targets[int(idx)].as_py()
                if raw is None:
                    continue
                if isinstance(raw, list) and raw and isinstance(raw[0], list):
                    # Native 2D multivariate [V, T]
                    try:
                        mat = np.asarray(raw, dtype=np.float32)
                    except Exception:
                        continue
                    if mat.ndim == 2:
                        if len(ds_mv) < max_mv_per_ds:
                            ds_mv.extend(_sample_2d_windows(mat, total_len, target_v=4, max_wins=4, rng=rng))
                        if len(ds_uni) < max_uni_per_ds:
                            c = int(rng.integers(0, mat.shape[0]))
                            ds_uni.extend(_sample_1d_windows(mat[c], total_len, max_wins=2, rng=rng))
                else:
                    arr = _to_1d_float32(raw)
                    if arr is None:
                        continue
                    if len(ds_uni) < max_uni_per_ds:
                        ds_uni.extend(_sample_1d_windows(arr, total_len, max_wins=3, rng=rng))
                    if arr.shape[0] >= total_len and len(panel_1d) < 400:
                        panel_1d.append(arr)
                if len(ds_uni) >= max_uni_per_ds and len(ds_mv) >= max_mv_per_ds:
                    break

        # Also group same-dataset equal-length panel series into 4-variate windows
        if len(ds_mv) < max_mv_per_ds // 2 and len(panel_1d) >= 8:
            by_len: dict[int, list[np.ndarray]] = {}
            for a in panel_1d:
                by_len.setdefault(a.shape[0], []).append(a)
            for seg_len, grp in by_len.items():
                if len(grp) < 4:
                    continue
                need = min(max_mv_per_ds // 2, len(grp) * 2)
                for _ in range(need):
                    picks = rng.choice(len(grp), size=4, replace=False)
                    s = int(rng.integers(0, seg_len - total_len + 1)) if seg_len > total_len else 0
                    mat = np.stack([grp[p][s : s + total_len] for p in picks], axis=0)
                    if np.isfinite(mat[:, -64:]).mean() >= 0.7 and np.isfinite(mat[:, :-64]).mean() >= 0.7:
                        ds_mv.append(mat)
                    if len(ds_mv) >= max_mv_per_ds:
                        break

        ds_uni = ds_uni[:max_uni_per_ds]
        ds_mv = ds_mv[:max_mv_per_ds]
        uni_wins.extend(ds_uni)
        mv_wins.extend(ds_mv)
        per_ds_stats[ds_name] = {"uni": len(ds_uni), "mv": len(ds_mv)}
        print(f"  [GiftEvalPretrain] {ds_name:34s} -> uni={len(ds_uni):4d}, mv={len(ds_mv):4d}", flush=True)

    uni_arr = np.asarray(uni_wins, dtype=np.float32)
    mv_arr = np.asarray(mv_wins, dtype=np.float32)
    rng.shuffle(uni_arr, axis=0)
    rng.shuffle(mv_arr, axis=0)
    np.save(uni_path, uni_arr)
    np.save(mv_path, mv_arr)
    print(f"[GiftEvalPretrain] saved uni={uni_arr.shape}, mv={mv_arr.shape}", flush=True)
    return {"uni_shape": list(uni_arr.shape), "mv_shape": list(mv_arr.shape), "per_dataset": per_ds_stats}


def build_chronos_real(
    out_dir: Path,
    total_len: int = 1088,
    max_per_ds: int = 2500,
    seed: int = 20261213,
) -> dict[str, Any]:
    out_path = out_dir / "chronos_uni.npy"
    if out_path.exists():
        arr = np.load(out_path, mmap_mode="r")
        print(f"[Chronos] cached: {arr.shape}", flush=True)
        return {"shape": list(arr.shape), "datasets": CHRONOS_CLEAN_DATASETS}

    for ds_name in CHRONOS_CLEAN_DATASETS:
        assert_leak_free(ds_name)

    rng = np.random.default_rng(seed)
    api = HfApi()
    all_files = api.list_repo_files("autogluon/chronos_datasets", repo_type="dataset")
    by_ds: dict[str, list[str]] = {}
    for f in all_files:
        if f.endswith(".parquet"):
            top = f.split("/")[0]
            by_ds.setdefault(top, []).append(f)

    wins: list[np.ndarray] = []
    stats: dict[str, int] = {}
    for ds_name in CHRONOS_CLEAN_DATASETS:
        files = sorted(by_ds.get(ds_name, []))
        if not files:
            print(f"  [Chronos] skip missing {ds_name}", flush=True)
            continue
        ds_wins: list[np.ndarray] = []
        for rf in files[:2]:
            try:
                local = hf_hub_download("autogluon/chronos_datasets", rf, repo_type="dataset")
                tbl = pq.read_table(local, columns=["target"])
            except Exception as e:
                print(f"  [Chronos] err {rf}: {e}", flush=True)
                continue
            col = tbl["target"]
            n_rows = len(col)
            for idx in rng.permutation(n_rows)[: min(n_rows, 3000)]:
                arr = _to_1d_float32(col[int(idx)].as_py())
                if arr is None:
                    continue
                ds_wins.extend(_sample_1d_windows(arr, total_len, max_wins=3, rng=rng))
                if len(ds_wins) >= max_per_ds:
                    break
            if len(ds_wins) >= max_per_ds:
                break
        ds_wins = ds_wins[:max_per_ds]
        wins.extend(ds_wins)
        stats[ds_name] = len(ds_wins)
        print(f"  [Chronos] {ds_name:34s} -> uni={len(ds_wins):4d}", flush=True)

    arr = np.asarray(wins, dtype=np.float32)
    rng.shuffle(arr, axis=0)
    np.save(out_path, arr)
    print(f"[Chronos] saved {arr.shape}", flush=True)
    return {"shape": list(arr.shape), "per_dataset": stats}


def build_quito_mv(
    out_dir: Path,
    total_len: int = 1088,
    max_wins_per_file: int = 15000,
    seed: int = 20261214,
) -> dict[str, Any]:
    out_path = out_dir / "quito_mv.npy"
    if out_path.exists():
        arr = np.load(out_path, mmap_mode="r")
        print(f"[Quito] cached: {arr.shape}", flush=True)
        return {"shape": list(arr.shape)}

    rng = np.random.default_rng(seed)
    wins: list[np.ndarray] = []
    stats: dict[str, int] = {}
    for rf in [
        "v20260315/pretrain_hour-00001-of-00001.parquet",
        "v20260315/pretrain_min-00001-of-00001.parquet",
    ]:
        print(f"  [Quito] downloading {rf}...", flush=True)
        local = hf_hub_download("hq-bench/quito-corpus", rf, repo_type="dataset")
        pf = pq.ParquetFile(local)
        cols = ["item_id", "ind_1", "ind_2", "ind_3", "ind_4", "ind_5"]
        file_wins: list[np.ndarray] = []
        # Stream row groups; rows are grouped by item_id (in chronological order)
        cur_id = None
        buf: list[np.ndarray] = []

        def flush_item(chunks: list[np.ndarray]) -> None:
            if not chunks:
                return
            mat = np.concatenate(chunks, axis=1)  # [5, T]
            if mat.shape[1] >= total_len:
                n_take = min(4, max(1, (mat.shape[1] - total_len) // 512 + 1))
                starts = rng.integers(0, mat.shape[1] - total_len + 1, size=n_take)
                for s in starts:
                    w = mat[:, s : s + total_len].copy()
                    if np.isfinite(w).mean() >= 0.8 and float(np.median(np.nanstd(w[:, :-64], axis=1))) > 1e-7:
                        file_wins.append(w)

        rg_order = rng.permutation(pf.num_row_groups)
        for rg_idx in rg_order:
            tbl = pf.read_row_group(int(rg_idx), columns=cols)
            ids = tbl["item_id"].to_numpy(zero_copy_only=False)
            vals = np.stack([tbl[f"ind_{k}"].to_numpy(zero_copy_only=False).astype(np.float32) for k in range(1, 6)], axis=0)
            # Split contiguous runs of identical item_id inside this row group
            change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
            bounds = np.concatenate([[0], change, [len(ids)]])
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b - a < total_len:
                    continue
                mat = vals[:, a:b]
                n_take = min(3, max(1, (mat.shape[1] - total_len) // 512 + 1))
                starts = rng.integers(0, mat.shape[1] - total_len + 1, size=n_take)
                for s in starts:
                    w = mat[:, s : s + total_len].copy()
                    if np.isfinite(w).mean() >= 0.8 and float(np.median(np.nanstd(w[:, :-64], axis=1))) > 1e-7:
                        file_wins.append(w)
                if len(file_wins) >= max_wins_per_file:
                    break
            if len(file_wins) >= max_wins_per_file:
                break

        file_wins = file_wins[:max_wins_per_file]
        wins.extend(file_wins)
        stats[rf] = len(file_wins)
        print(f"  [Quito] {rf} -> mv5={len(file_wins)}", flush=True)

    arr = np.asarray(wins, dtype=np.float32)
    rng.shuffle(arr, axis=0)
    np.save(out_path, arr)
    print(f"[Quito] saved {arr.shape}", flush=True)
    return {"shape": list(arr.shape), "per_file": stats}


def build_freshretail_cov(
    out_dir: Path,
    total_len: int = 1088,
    max_uni: int = 20000,
    max_mv: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    out_keys = ("uni_target", "uni_past_cov", "uni_fut_cov", "mv_target", "mv_fut_cov")
    if all((out_dir / f"fr_{k}.npy").exists() for k in out_keys):
        info = {k: list(np.load(out_dir / f"fr_{k}.npy", mmap_mode="r").shape) for k in out_keys}
        print(f"[FreshRetailNet-LT] cached: {info}", flush=True)
        return info

    rng = np.random.default_rng(seed)
    print("  [FreshRetailNet-LT] downloading data/train.parquet (315MB)...", flush=True)
    local = hf_hub_download("Dingdong-Inc/FreshRetailNet-LT", "data/train.parquet", repo_type="dataset")
    cols = [
        "store_id",
        "product_id",
        "dt",
        "hours_sale",
        "hours_stock_status",
        "discount",
        "activity_flag",
        "holiday_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ]
    df = pq.read_table(local, columns=cols).to_pandas()
    df = df.sort_values(["store_id", "product_id", "dt"], kind="mergesort")

    # FreshRetailNet-LT spans up to ~90 days (2160h); accept series with >= 75% of total_len and left-NaN-pad
    min_hours = max(1088, int(total_len * 0.75))
    min_days = (min_hours + 23) // 24
    uni_t, uni_p, uni_f = [], [], []
    by_store: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _pad_or_slice(arr: np.ndarray, start: int) -> np.ndarray:
        if arr.shape[-1] >= total_len:
            return arr[..., start : start + total_len]
        out = np.full(arr.shape[:-1] + (total_len,), np.nan, dtype=np.float32)
        out[..., -arr.shape[-1] :] = arr
        return out

    grouped = df.groupby(["store_id", "product_id"], sort=False)
    keys = list(grouped.groups.keys())
    rng.shuffle(keys)

    for store_id, prod_id in keys:
        if len(uni_t) >= max_uni and len(by_store) >= 350:
            break
        sub = grouped.get_group((store_id, prod_id))
        n_days = len(sub)
        if n_days < min_days:
            continue
        sales = np.concatenate(sub["hours_sale"].to_list()).astype(np.float32)
        stock = np.concatenate(sub["hours_stock_status"].to_list()).astype(np.float32)
        if sales.shape[0] < min_hours or np.nanstd(sales) < 1e-5:
            continue
        daily_cov = np.stack(
            [
                sub["discount"].to_numpy(dtype=np.float32),
                sub["activity_flag"].to_numpy(dtype=np.float32),
                sub["holiday_flag"].to_numpy(dtype=np.float32),
                sub["precpt"].to_numpy(dtype=np.float32),
                sub["avg_temperature"].to_numpy(dtype=np.float32),
                sub["avg_humidity"].to_numpy(dtype=np.float32),
                sub["avg_wind_level"].to_numpy(dtype=np.float32),
            ],
            axis=0,
        )
        fut_cov = np.repeat(daily_cov, 24, axis=1)

        s = int(rng.integers(0, sales.shape[0] - total_len + 1)) if sales.shape[0] > total_len else 0
        if len(uni_t) < max_uni:
            w_t = _pad_or_slice(sales, s)
            if np.nanstd(w_t[:-128]) > 1e-5:
                uni_t.append(w_t[None, :])
                uni_p.append(_pad_or_slice(stock, s)[None, :])
                uni_f.append(_pad_or_slice(fut_cov, s))

        st = int(store_id)
        if len(by_store.get(st, [])) < 12:
            tail_s = max(0, sales.shape[0] - total_len)
            by_store.setdefault(st, []).append((_pad_or_slice(sales, tail_s), _pad_or_slice(fut_cov[2:], tail_s)))

    mv_t, mv_f = [], []
    for st, items in by_store.items():
        if len(items) < 3:
            continue
        n_draws = min(max(1, max_mv // max(1, len(by_store))), len(items) * 2)
        for _ in range(n_draws):
            picks = rng.choice(len(items), size=3, replace=False)
            tgts = np.stack([items[p][0] for p in picks], axis=0)
            fc = items[picks[0]][1]
            mv_t.append(tgts)
            mv_f.append(fc)
            if len(mv_t) >= max_mv:
                break
        if len(mv_t) >= max_mv:
            break

    arrays = {
        "uni_target": np.asarray(uni_t, dtype=np.float32),
        "uni_past_cov": np.asarray(uni_p, dtype=np.float32),
        "uni_fut_cov": np.asarray(uni_f, dtype=np.float32),
        "mv_target": np.asarray(mv_t, dtype=np.float32),
        "mv_fut_cov": np.asarray(mv_f, dtype=np.float32),
    }
    for k, v in arrays.items():
        np.save(out_dir / f"fr_{k}.npy", v)
    info = {k: list(v.shape) for k, v in arrays.items()}
    print(f"[FreshRetailNet-LT] saved mmap .npy: {info}", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free real pretraining cache (timeh2o-v1 style).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/kashif/Work/tsfm-autoresearch/data_cache/real_pretrain_v1"),
    )
    parser.add_argument("--total-len", type=int, default=1088)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    manifest: dict[str, Any] = {
        "total_len": args.total_len,
        "blocklist_substrings": list(BENCHMARK_BLOCKLIST_SUBSTRINGS),
        "blocklist_exact": sorted(BENCHMARK_BLOCKLIST_EXACT),
        "sources": {},
    }
    manifest["sources"]["freshretail"] = build_freshretail_cov(args.output_dir, total_len=args.total_len)
    manifest["sources"]["chronos"] = build_chronos_real(args.output_dir, total_len=args.total_len)
    manifest["sources"]["gifteval_pretrain"] = build_gifteval_pretrain(args.output_dir, total_len=args.total_len)
    manifest["sources"]["quito"] = build_quito_mv(args.output_dir, total_len=args.total_len)
    manifest["build_seconds"] = time.perf_counter() - t0
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n=== Real pretrain cache complete in {manifest['build_seconds']:.1f}s -> {args.output_dir} ===", flush=True)


if __name__ == "__main__":
    main()
