"""从外部 JSON 加载率定配置及物理参数搜索范围。"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_type_hints


@dataclass
class DataConfig:
    parquet_path: str
    align_start_date: str
    align_end_date: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    min_days_per_station: int
    temperature_unit: str
    cluster_csv_path: str = ""
    cluster_csv_station_col: str = "station_id"
    cluster_csv_cluster_col: str = "Cluster"
    expected_cluster_count: int = 0
    strict_cluster_count: bool = False
    station_col: str = "Station_ID"
    date_col: str = "Date"
    precip_col: str = "P"
    temp_col: str = "T"
    pet_col: str = "PET"
    day_length_col: str = "Day_Length_Frac"
    runoff_col: str = "Runoff"
    fveg_col: str = "f_veg"


@dataclass
class TrainConfig:
    seed: int
    objective: str
    warmup_days: int
    enable_cluster_warmstart: bool
    cma_population_size: int
    cma_max_iterations: int
    cma_sigma: float
    cma_patience: int
    cma_restarts: int
    restart_spread: float
    initial_spread: float
    daily_balance_tolerance_mm: float
    cumulative_balance_tolerance_mm: float
    max_station_count: int = 0
    num_workers: int = 0
    progress_print_every_generation: int = 0
    resume_skip_completed: bool = True
    cluster_pretrain_population_size: int = 0
    cluster_pretrain_max_iterations: int = 0
    cluster_pretrain_patience: int = 0
    cluster_pretrain_station_sample: int = 0
    warmstart_use_process_pool: bool = True
    warmstart_workers: int = 0
    enable_population_batch_eval: bool = True
    cma_retry_failed: bool = False
    cma_retry_population_scale: float = 0
    cma_retry_iteration_scale: float = 0


@dataclass
class ExportConfig:
    results_root: str


def load_config():
    parser = argparse.ArgumentParser(description="Station-wise six-store PBM calibration.")
    parser.add_argument("--config", type=Path, default=os.environ.get("PBM_CONFIG"))
    classes = {"data": DataConfig, "training": TrainConfig, "export": ExportConfig}
    for cls in classes.values():
        hints = get_type_hints(cls)
        for field in fields(cls):
            kwargs = {"default": argparse.SUPPRESS}
            if hints[field.name] is bool:
                kwargs["action"] = argparse.BooleanOptionalAction
            else:
                kwargs["type"] = hints[field.name]
            parser.add_argument(f"--{field.name}", **kwargs)
    args = vars(parser.parse_args())
    path = args.pop("config")
    if path is None:
        parser.error("Provide --config or set PBM_CONFIG to an external JSON file.")
    path = path.resolve()
    settings = json.loads(path.read_text(encoding="utf-8-sig"))
    configs = []
    for section, cls in classes.items():
        overrides = {field.name: args[field.name] for field in fields(cls) if field.name in args}
        configs.append(cls(**{**settings[section], **overrides}))
    data, training, export = configs
    for obj, key in ((data, "parquet_path"), (data, "cluster_csv_path"), (export, "results_root")):
        value = getattr(obj, key)
        if value:
            setattr(obj, key, str((path.parent / value).resolve()))
    return data, training, export, settings["parameter_bounds"]
