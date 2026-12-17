# Phase 2 Egg Model Evaluation: Dead-End-Free Topology, 32-Edge Sparse Pruning & Split Factors

## 1. Executive Summary

- **Deck & Cached 3D Truth**: `D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA` (`123` steps, `3600.0` days), cached 3D truth from `reports\egg_gpsnet_123\trajectories.npz` (zero 3D simulation executed).
- **Locked File Integrity**: All 10 core solver files match baseline SHA-256 (`True`), all 15 `reports/egg_gpsnet_123/*` files match baseline SHA-256 (`True`), overall `all_match=True`.
- **Topology & Dead-End Elimination**:
  - `manual_15_native`: `15` edges, `150` cells (**`18` dangling dead-end cells**), `42` params, `Failure=False`.
  - `manual_15_deadend_free`: `15` edges, `132` cells (**`0` dead-end cells**), `42` params, `Failure=False`.
  - `full_32_sparse_pruned`: `32` candidate edges (`268` cells) -> pruned to **`22` active edges** (`188` cells, **`0` dead-end cells**), `Failure=False`.

## 2. Model Comparison: Topology, Solver Stats, Mass Balance & Calibration

| Model | Edges | Cells | Dead-End Cells | Params | Failure | Water MB RelErr | Oil MB RelErr | Data Misfit Init -> Opt | Cal Time [s] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Manual 15 Native (Legacy GPSNet) | 15 | 150 | 18 | 42 | False | 2.385e-09 | 1.109e-09 | 2.7859e-01 -> 3.2007e-03 | 48.55 |
| Manual 15 Dead-End-Free | 15 | 132 | 0 | 42 | False | 5.163e-13 | 2.611e-13 | 2.4214e-01 -> 3.7754e-03 | 41.50 |
| Full 32 Sparse-Pruned + Refit | 22 | 188 | 0 | 56 | False | 7.330e-14 | 4.368e-14 | 1.6123e-01 -> 9.3727e-04 | 232.80 |

## 3. Field-Wide Accuracy Against Cached 3D Egg Truth

| Series | Unit | Native 15 RMSE | DeadEndFree 15 RMSE | Pruned 32 RMSE | Ref CumVol [m3] | Native 15 CumVol Err | DeadEndFree 15 CumVol Err | Pruned 32 CumVol Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FOPR | m3/day | 9.465 | 10.125 | 3.475 | 496432.1 | -2.82% | -3.01% | -0.50% |
| FWPR | m3/day | 9.478 | 10.128 | 3.391 | 1793166.3 | +0.78% | +0.83% | +0.14% |
| FWCT | frac | 0.015 | 0.016 | 0.005 | N/A | N/A | N/A | N/A |
| FWIR | m3/day | 0.000 | 0.000 | 0.810 | 2289600.0 | +0.00% | +0.00% | -0.00% |
| mean_inj_bhp | bar | 0.808 | 0.621 | 0.701 | N/A | N/A | N/A | N/A |
| mean_prod_bhp | bar | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A | N/A |

## 4. Sparse Pruning Progression (32 -> 22 Edges)

| Round | Stage | Edges Before | Edges After | Pruned | Sparse Mode | Data Misfit Opt | Sparse Loss Opt | Time [s] |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| 0 | sparse_round_0 | 32 | 22 | 10 | scaled_l1 | 3.2494e-03 | 2.2135e-01 | 99.59 |
| 1 | sparse_round_1 | 22 | 22 | 0 | scaled_l1 | 2.6022e-03 | 1.8383e-01 | 57.54 |

- **Kept original edge indices**: `[1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 16, 17, 18, 19, 20, 22, 23, 25, 28, 29, 31]`
- **Pruned original edge indices**: `[0, 5, 12, 14, 15, 21, 24, 26, 27, 30]`

## 5. Waterflood Split Factors & Conservation Verification

Split factors computed across 5 regimes (`static_trans`, `stage_0_1200d`, `stage_1200_2400d`, `stage_2400_3600d`, `full_cycle`) for both `manual_15_deadend_free` and `full_32_sparse_pruned`:

- `manual_15_deadend_free`: max inj row-sum err = `1.110e-16`, max prod row-sum err = `1.110e-16`, max well-node water MB residual = `2.432e-08`
- `full_32_sparse_pruned`: max inj row-sum err = `2.220e-16`, max prod row-sum err = `2.220e-16`, max well-node water MB residual = `7.520e-09`

### Full-Cycle (0-3600d) Injector-to-Producer Allocation (`full_32_sparse_pruned`)

| Injector | PROD1 | PROD2 | PROD3 | PROD4 | Row Sum |
| :--- | :---: | :---: | :---: | :---: | :---: |
| INJECT1 | 0.0% | 69.3% | 13.7% | 17.0% | 1.000000 |
| INJECT2 | 50.4% | 0.0% | 8.1% | 41.5% | 1.000000 |
| INJECT3 | 37.7% | 19.9% | 23.3% | 19.1% | 1.000000 |
| INJECT4 | 0.0% | 100.0% | 0.0% | 0.0% | 1.000000 |
| INJECT5 | 29.8% | 39.0% | 23.9% | 7.3% | 1.000000 |
| INJECT6 | 44.5% | 0.0% | 32.1% | 23.4% | 1.000000 |
| INJECT7 | 0.0% | 100.0% | 0.0% | 0.0% | 1.000000 |
| INJECT8 | 6.9% | 66.3% | 0.0% | 26.8% | 1.000000 |

## 6. Generated Plots & Artifacts

- `plots/egg_topology_comparison.png`
- `plots/egg_split_factors_heatmap.png`
- `plots/egg_pruning_history.png`
- `plots/egg_curves_comparison.png`
- `metrics.json`, `trajectories.npz`, `REPORT.md`
- Split-factor CSVs (`manual_15_*.csv` and `pruned_32_*.csv`)
