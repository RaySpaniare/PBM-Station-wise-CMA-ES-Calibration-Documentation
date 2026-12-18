# -*- coding: utf-8 -*-
'''
@File    :   data_pipeline.py
@Time    :   2026-04-06
@Desc    :   Data preparation utilities for station-wise PBM upper-bound calibration.
           The module enforces a strict "7-cluster" check at the pipeline entrance. Workflow:
           1) Read the long-format hydrological table and attach `cluster_id` (prefer the column
              already in the main table; if missing, bridge from the cluster CSV).
           2) Build continuous time series per station and split into train/val/test segments.
           3) Return a list of StationSplitData objects containing cluster_id, f_veg, date arrays,
              forcing arrays and observed runoff arrays for CMA-ES calibration.
           If the detected cluster count does not match `expected_cluster_count`, the function
           raises an error to avoid training on corrupted cluster labels. The module also
           handles temperature unit correction, forcing bounds clipping and minimum-sample-length filtering.
@Notice  :   When `strict_cluster_count=True`, the function will abort if the cluster count before
           or after filtering does not match the expected value.
'''

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DataConfig


@dataclass
class StationSplitData:
    station_id: str
    cluster_id: int
    f_veg: float
    train_dates: np.ndarray
    train_forcings: np.ndarray
    train_qobs: np.ndarray
    val_dates: np.ndarray
    val_forcings: np.ndarray
    val_qobs: np.ndarray
    test_dates: np.ndarray
    test_forcings: np.ndarray
    test_qobs: np.ndarray


def load_hydro_dataframe(parquet_path: str) -> pd.DataFrame:
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError("Failed to read parquet file. Please install pyarrow and verify file integrity.") from exc

    if df.empty:
        raise RuntimeError("Input dataframe is empty; cannot proceed with PBM calibration.")
    return df


def _require_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Input data missing required columns: {missing}; current columns: {list(df.columns)}")


def _normalize_station_id(raw: str) -> str:
    val = str(raw).strip()
    return val if val.startswith("camels_") else f"camels_{val}"


def _infer_cluster_col(columns: List[str]) -> str:
    candidates = ["cluster_id", "Cluster", "cluster", "climate_cluster"]
    for c in candidates:
        if c in columns:
            return c
    raise KeyError("Cluster column not found. Expect one of: cluster_id/Cluster/cluster/climate_cluster")


def _attach_cluster_id(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    work = df.copy()

    # Prefer an existing cluster column in the main table to avoid additional mapping overhead.
    local_cluster_col = None
    for cand in ["cluster_id", "Cluster", "cluster", "climate_cluster"]:
        if cand in work.columns:
            local_cluster_col = cand
            break

    if local_cluster_col is not None:
        cluster_raw = pd.to_numeric(work[local_cluster_col], errors="coerce")
        if not np.isfinite(cluster_raw).all() or not cluster_raw.mod(1).eq(0).all():
            raise ValueError(f"Main table cluster column {local_cluster_col} contains non-parsable values")
        work["__cluster_id"] = cluster_raw.astype(np.int64)
        return work

    cluster_csv = Path(cfg.cluster_csv_path)
    if not cfg.cluster_csv_path or not cluster_csv.is_file():
        raise FileNotFoundError(f"Main table lacks a cluster column and cluster CSV not found: {cluster_csv}")

    cluster_df = pd.read_csv(cluster_csv, dtype={cfg.cluster_csv_station_col: str})
    _require_columns(cluster_df, [cfg.cluster_csv_station_col])

    cluster_col = cfg.cluster_csv_cluster_col
    if cluster_col not in cluster_df.columns:
        cluster_col = _infer_cluster_col(list(cluster_df.columns))

    _require_columns(work, [cfg.station_col])
    map_df = cluster_df[[cfg.cluster_csv_station_col, cluster_col]].dropna().copy()
    map_df[cfg.cluster_csv_station_col] = map_df[cfg.cluster_csv_station_col].astype(str).str.strip()
    map_df["__station_norm"] = map_df[cfg.cluster_csv_station_col].map(_normalize_station_id)
    if map_df.groupby("__station_norm")[cluster_col].nunique().gt(1).any():
        raise ValueError("Cluster CSV has conflicting labels for a station.")
    map_df = map_df.drop_duplicates(subset=["__station_norm"], keep="first")

    work["__station_norm"] = work[cfg.station_col].astype(str).map(_normalize_station_id)
    merged = work.merge(
        map_df[["__station_norm", cluster_col]],
        on="__station_norm",
        how="left",
        suffixes=("", "_map"),
    )

    if merged[cluster_col].isna().any():
        miss_sites = (
            merged.loc[merged[cluster_col].isna(), cfg.station_col]
            .astype(str)
            .drop_duplicates()
            .head(8)
            .tolist()
        )
        raise ValueError(f"Cluster mapping failed; the following stations lack cluster_id: {miss_sites}")

    cluster_raw = pd.to_numeric(merged[cluster_col], errors="coerce")
    if not np.isfinite(cluster_raw).all() or not cluster_raw.mod(1).eq(0).all():
        raise ValueError("Cluster mapping produced non-parsable cluster values")

    merged["__cluster_id"] = cluster_raw.astype(np.int64)
    merged = merged.drop(columns=["__station_norm"]) if "__station_norm" in merged.columns else merged
    return merged


def _split_lengths(total_days: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    if total_days < 3:
        raise ValueError("Station length must be at least 3 days to split train/val/test")

    n_train = max(1, int(np.floor(total_days * train_ratio)))
    n_val = max(1, int(np.floor(total_days * val_ratio)))
    n_test = total_days - n_train - n_val

    if n_test < 1:
        if n_train > n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        n_test = total_days - n_train - n_val

    if n_test < 1:
        n_test = 1
        n_train = max(1, n_train - 1)

    return int(n_train), int(n_val), int(n_test)


def build_station_split_data(df: pd.DataFrame, cfg: DataConfig) -> Tuple[List[StationSplitData], Dict[str, object]]:
    required = [
        cfg.station_col,
        cfg.date_col,
        cfg.precip_col,
        cfg.temp_col,
        cfg.pet_col,
        cfg.day_length_col,
        cfg.runoff_col,
        cfg.fveg_col,
    ]
    _require_columns(df, required)

    ratio_sum = float(cfg.train_ratio + cfg.val_ratio + cfg.test_ratio)
    if not all(0 < ratio < 1 for ratio in (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)) or abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1")

    if cfg.temperature_unit not in {"celsius", "kelvin"}:
        raise ValueError("temperature_unit must be celsius or kelvin.")
    if cfg.min_days_per_station < 3 or (cfg.strict_cluster_count and cfg.expected_cluster_count < 1):
        raise ValueError("Check the minimum station length and expected cluster count.")
    align_start = pd.Timestamp(cfg.align_start_date)
    align_end = pd.Timestamp(cfg.align_end_date)
    if align_end < align_start:
        raise ValueError("align_end_date cannot be earlier than align_start_date")
    required_span_days = int((align_end - align_start).days + 1)

    work = _attach_cluster_id(df=df, cfg=cfg)
    work[cfg.date_col] = pd.to_datetime(work[cfg.date_col], errors="raise").dt.normalize()
    if work[cfg.date_col].isna().any() or work[cfg.station_col].isna().any():
        raise ValueError("Each input row requires a station ID and date.")
    calendar = pd.date_range(align_start, align_end, freq="D")
    work = work.sort_values([cfg.station_col, cfg.date_col], kind="mergesort")

    total_clusters = sorted(int(v) for v in work["__cluster_id"].dropna().astype(np.int64).unique().tolist())
    if bool(cfg.strict_cluster_count) and len(total_clusters) != int(cfg.expected_cluster_count):
        raise RuntimeError(
            f"Cluster detection anomaly: found {len(total_clusters)} clusters, expected {int(cfg.expected_cluster_count)}."
            f" Detected cluster labels: {total_clusters}"
        )

    station_data: List[StationSplitData] = []
    stats: Dict[str, object] = {
        "total_station_count": 0,
        "accepted_station_count": 0,
        "skipped_time_window_station_count": 0,
        "skipped_missing_station_count": 0,
        "skipped_short_station_count": 0,
        "total_cluster_count": len(total_clusters),
        "total_cluster_labels": total_clusters,
        "align_start_date": str(align_start.date()),
        "align_end_date": str(align_end.date()),
    }

    for station_id_raw, station_df in work.groupby(cfg.station_col, sort=False):
        stats["total_station_count"] += 1

        station_id = str(station_id_raw)
        station_df = station_df.sort_values(cfg.date_col, kind="mergesort")
        station_cluster_vals = station_df["__cluster_id"].dropna().astype(np.int64).unique()
        if station_cluster_vals.size != 1:
            raise RuntimeError(f"Station {station_id} maps to multiple clusters: {station_cluster_vals.tolist()}")
        cluster_id = int(station_cluster_vals[0])

        # Strict time clipping: keep only the configured alignment window.
        station_min_date = pd.to_datetime(station_df[cfg.date_col].min(), errors="coerce")
        station_max_date = pd.to_datetime(station_df[cfg.date_col].max(), errors="coerce")
        if pd.isna(station_min_date) or pd.isna(station_max_date):
            stats["skipped_time_window_station_count"] += 1
            warnings.warn(
                f"Station {station_id} has unparseable dates and was skipped",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        if (station_min_date > align_start) or (station_max_date < align_end):
            stats["skipped_time_window_station_count"] += 1
            warnings.warn(
                f"Station {station_id} does not cover the required window {align_start.date()}~{align_end.date()} and was skipped",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        station_df = station_df[
            (station_df[cfg.date_col] >= align_start) & (station_df[cfg.date_col] <= align_end)
        ].copy()
        if station_df.empty:
            stats["skipped_time_window_station_count"] += 1
            warnings.warn(
                f"Station {station_id} has no valid records within the strict time window and was skipped",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        # 物理状态逐日推进。缺日或重复日期不能当作连续的一天。
        if not pd.DatetimeIndex(station_df[cfg.date_col]).equals(calendar):
            stats["skipped_time_window_station_count"] += 1
            warnings.warn(f"Station {station_id} has missing or duplicate dates and was skipped.", RuntimeWarning)
            continue
        total_days = len(station_df)
        if total_days < cfg.min_days_per_station:
            stats["skipped_short_station_count"] += 1
            continue

        forcing_columns = [cfg.precip_col, cfg.temp_col, cfg.pet_col, cfg.day_length_col]
        forcings = station_df[forcing_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if cfg.temperature_unit == "kelvin":
            forcings[:, 1] -= 273.15
        cover = pd.to_numeric(station_df[cfg.fveg_col], errors="coerce").to_numpy(dtype=np.float64)
        if (not np.isfinite(forcings).all() or np.any(forcings[:, (0, 2, 3)] < 0)
                or np.any(forcings[:, 3] > 1) or not np.isfinite(cover).all()
                or np.any((cover < 0) | (cover > 1)) or not np.allclose(cover, cover[0], rtol=0, atol=1e-12)):
            stats["skipped_missing_station_count"] += 1
            warnings.warn(f"Station {station_id} has invalid forcing or nonconstant canopy cover and was skipped.", RuntimeWarning)
            continue

        # 径流缺测不影响物理递推，也不能被填补为有效观测。
        qobs = pd.to_numeric(station_df[cfg.runoff_col], errors="coerce").to_numpy(dtype=np.float64)
        qobs = np.where(np.isfinite(qobs) & (qobs >= 0), qobs, np.nan)
        dates = station_df[cfg.date_col].to_numpy()
        fveg_val = float(cover[0])

        n_train, n_val, n_test = _split_lengths(
            total_days=total_days,
            train_ratio=float(cfg.train_ratio),
            val_ratio=float(cfg.val_ratio),
        )
        train_end = n_train
        val_end = n_train + n_val

        station_data.append(
            StationSplitData(
                station_id=station_id,
                cluster_id=cluster_id,
                f_veg=fveg_val,
                train_dates=dates[:train_end],
                train_forcings=forcings[:train_end],
                train_qobs=qobs[:train_end],
                val_dates=dates[train_end:val_end],
                val_forcings=forcings[train_end:val_end],
                val_qobs=qobs[train_end:val_end],
                test_dates=dates[val_end : val_end + n_test],
                test_forcings=forcings[val_end : val_end + n_test],
                test_qobs=qobs[val_end : val_end + n_test],
            )
        )
        stats["accepted_station_count"] += 1

    accepted_clusters = sorted({int(s.cluster_id) for s in station_data})
    stats["accepted_cluster_count"] = int(len(accepted_clusters))
    stats["accepted_cluster_labels"] = accepted_clusters

    if cfg.strict_cluster_count and len(accepted_clusters) != cfg.expected_cluster_count:
        raise ValueError(
            f"Expected {cfg.expected_cluster_count} clusters after filtering; retained {accepted_clusters}."
        )

    station_data.sort(key=lambda x: x.station_id)
    return station_data, stats
