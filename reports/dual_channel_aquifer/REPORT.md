# Controlled Validation: Dual-Channel Parallel Edges + Virtual Aquifer vs Single-Channel Baseline

## 1. Executive Summary

- **Fine-Grid Synthetic Truth**: `20 x 10 x 2` 2-layer heterogeneous reservoir (`k_layer0 = 1500 mD` fast thief zone, `k_layer1 = 25 mD` slow matrix, `kz = 0.01 mD`) + internal large-PV edge aquifer (`sW0=1.0`, `cW=5e-5/bar`, `cR=2e-5/bar`).
- **Schedule & Regime**: `40` steps (`1400` days), total water injection `263219.4 m3` vs total produced water `161315.5 m3` (net voidage / pressure drawdown).
- **Ground-Truth Edge Aquifer Influx (`V_aq_true`)**: **`54155.8 m3`** (**`33.57%`** of total produced water; truth aquifer MB err = `7.968e-14`).
- **Surrogate Misfit Reduction**: `single_channel_no_aquifer` data misfit `1.5781e-01` vs `dual_channel_with_aquifer` **`3.3609e-02`** (**`78.70%` reduction**).
- **Quantitative Aquifer Recovery (`V_aq_est`)**: **`47333.9 m3`** (**`27.21%`** of total produced water in surrogate; `V_aq_est / V_aq_true = 0.874`).

## 2. Solver Completion & Global Mass Balance

| Simulation | Edges | Cells | Failure | Water MB RelErr | Oil MB RelErr | Data Misfit Opt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fine-Grid 2-Layer+Aquifer Truth | - | 400 | False | 4.121e-15 | 8.621e-14 | - |
| Single-Channel No-Aquifer | 4 | 28 | False | 3.765e-12 | 1.371e-12 | 1.5781e-01 |
| Dual-Channel + Virtual Aquifer | 8 | 53 | False | 5.639e-14 | 8.633e-13 | 3.3609e-02 |

## 3. Field Rate & Water-Cut RMSE Comparison

| Field Series | Unit | Single-Channel RMSE | Dual-Channel + Aquifer RMSE | RMSE Reduction |
| :--- | :---: | :---: | :---: | :---: |
| FOPR | m3/day | 83.097 | 39.173 | 52.86% |
| FWPR | m3/day | 72.872 | 10.360 | 85.78% |
| FWCT | frac | 0.093 | 0.052 | 44.35% |

## 4. Producer Inflow Source Shares (Full-Cycle, Including `AQUIFER`)

| Producer | INJ1 | INJ2 | AQUIFER | Row Sum |
| :--- | :---: | :---: | :---: | :---: |
| PROD1 | 32.25% | 42.45% | 25.30% | 1.000000 |
| PROD2 | 49.81% | 20.74% | 29.45% | 1.000000 |

## 5. Parallel Channel Summary (Fast vs Slow)

| Edge ID | Source | Target | Channel | Static G [m3/(s*Pa)] | Cum Water Prod [m3] | Cum Oil Prod [m3] |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| 0 | INJ1 | PROD1 | fast | 5.883e-10 | 30325.4 | 35920.7 |
| 1 | INJ1 | PROD1 | slow | 1.570e-14 | 1.6 | 235.7 |
| 2 | INJ1 | PROD2 | fast | 4.700e-10 | 39811.0 | 60228.9 |
| 3 | INJ1 | PROD2 | slow | 3.264e-14 | 1.5 | 251.1 |
| 4 | INJ2 | PROD1 | fast | 1.406e-10 | 39916.0 | 38341.5 |
| 5 | INJ2 | PROD1 | slow | 2.259e-14 | 1.6 | 251.5 |
| 6 | INJ2 | PROD2 | fast | 5.605e-11 | 16580.1 | 20230.1 |
| 7 | INJ2 | PROD2 | slow | 3.770e-14 | 1.5 | 267.3 |

## 6. Generated Plots & Artifacts

- `plots/dual_aquifer_curves_comparison.png`
- `plots/dual_aquifer_topology.png`
- `plots/dual_aquifer_split_heatmap.png`
- `metrics.json`, `trajectories.npz`, `REPORT.md`
- Split-factor CSVs (`split_factors_long.csv`, `inj_to_prod_allocation.csv`, `prod_from_source_share.csv`, `channel_split_summary.csv`)
