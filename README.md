# Station-wise CMA-ES calibration for the six-store PBM

This repository calibrates a daily catchment model independently for each station. The physical update follows the [Hydromoe-PBM reference at commit 5511d09](https://github.com/RaySpaniare/Hydromoe-PBM/blob/5511d09407e329acd2b282e665876b3a8d8443c0/pbm_core.py). A station-wise fit uses local observed runoff during its calibration period. Held-out scores measure temporal transfer with frozen station parameters.

## Six stores and seven process positions

The six stores, in restart order, are snow, canopy, soil, surface routing, upper groundwater, and lower groundwater. Rain–snow partition, melt, and canopy interception are also simulated.

| Position | Process | Export column |
| --- | --- | --- |
| F1 | Direct runoff based on initial soil saturation | `direct_runoff` |
| F2 | Soil evapotranspiration | `e_soil` |
| F3 | Soil drainage to upper groundwater | `groundwater_recharge` |
| F4 | Surface outflow | `q_surface` |
| F5 | Interflow | `q_interflow` |
| F6 | Deep percolation to lower groundwater | `deep_percolation` |
| F7 | Baseflow | `q_baseflow` |

F3 runs before F2 within the day. F1 and soil-capacity overflow feed surface routing. Outlet runoff is F4 + F5 + F7. Total ET is canopy evaporation plus F2. The model audits the daily residual $P-Q-ET-(S_t-S_{t-1})$ and the full-period residual $\sum (P-Q-ET) - (S_{\mathrm{end}}-S_{\mathrm{initial}})$ in mm. See the [reference equations](https://github.com/RaySpaniare/Hydromoe-PBM/blob/5511d09407e329acd2b282e665876b3a8d8443c0/MODEL_EQUATIONS.md).

## Setup and external configuration

Use Python 3.9 or later in a separate environment. Run `python -m pip install -r requirements.txt`, then:

```sh
python main.py --config /path/to/private-run.json
```

You can also set `PBM_CONFIG` and run `python main.py`. The JSON file has these sections. Relative paths resolve against that file.

| Section | Settings |
| --- | --- |
| `data` | `parquet_path`, `align_start_date`, `align_end_date`, `train_ratio`, `val_ratio`, `test_ratio`, `min_days_per_station`, `temperature_unit` (`celsius` or `kelvin`). Optionally set field mappings and `cluster_csv_path`. To enforce a cluster count, set both `strict_cluster_count` and `expected_cluster_count`. |
| `training` | `seed`, `objective` (`nse` or `mse`), `warmup_days`, `cma_population_size`, `cma_max_iterations`, `cma_sigma`, `cma_patience`, `cma_restarts`, `initial_spread`, `restart_spread`, `daily_balance_tolerance_mm`, `cumulative_balance_tolerance_mm`, `enable_cluster_warmstart`. Set the `cluster_pretrain_*` fields when warm start is enabled. Use `num_workers` to control station parallelism. |
| `export` | `results_root` |
| `parameter_bounds` | A pair of bounds for each parameter in `model_pbm.PARAM_NAMES`. Use `delta_et` for the soil ET transition interval. |

CMA-ES uses linear scaling from the unit cube to the external parameter bounds. This preserves the search mapping of this calibration workflow. Use `python main.py --help` for the available field and run overrides.

The default Parquet schema uses `Station_ID`, `Date`, `P`, `T`, `PET`, `Day_Length_Frac`, `Runoff`, and `f_veg`. Daily precipitation, PET, and runoff are in mm per day. Use a constant canopy fraction per station. Provide one forcing row per station per day. Missing or negative runoff observations remain masked for scoring. Stations with missing forcing days, duplicate dates or invalid forcing are reported and skipped.

## Calibration, replay, and outputs

Cluster warm start, when enabled, and station CMA-ES use only training observations after warm-up. Warm-up starts once, from empty stores. With the fitted parameters fixed, a single replay carries every store from training into validation and test. The replay fails the station if its physical or water-balance audit fails.

- `station_metrics.csv` records valid-day counts, metrics, balance diagnostics, and station status.
- `station_best_parameters.csv` exports each successful station's fitted parameters.
- `train_val_timeseries_predictions.parquet` and `test_timeseries_predictions.parquet` record the six stores, process fluxes, and residuals. Warm-up rows are labeled `Warmup`.
- `cmaes_optimization_history.csv` and `performance_summary.json` record optimization and run diagnostics.

Resume checks configuration, model code, station data and output coverage. Results produced by the earlier equations are recalculated under this implementation. Store inputs, private settings, and generated results outside the checkout.
