"""逐站率定六库七过程 PBM，并连续回放验证期和测试期。"""
from runtime_env import configure_numeric_threads

configure_numeric_threads()

from config import load_config
from data_pipeline import build_station_split_data, load_hydro_dataframe
from model_pbm import parameter_bounds
from trainer import run_stationwise_cmaes


def main() -> None:
    data, training, export, bounds = load_config()
    bounds = parameter_bounds(bounds)
    stations, stats = build_station_split_data(load_hydro_dataframe(data.parquet_path), data)
    print(f"Accepted stations: {stats['accepted_station_count']}/{stats['total_station_count']}")
    artifacts = run_stationwise_cmaes(stations, training, export, bounds)
    print(f"Results: {artifacts.output_dir}")
    if not artifacts.station_metrics_df["Status"].eq("ok").any():
        raise RuntimeError("No station calibrated successfully. See station_metrics.csv for reasons.")


if __name__ == "__main__":
    main()
