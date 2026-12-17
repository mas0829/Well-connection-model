# Fast 123-Step Egg Evaluation: Robust History Matching & SWOF Relative Permeability Inversion

## 1. Executive Summary

- **Deck & Reference**: `D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA` (`123` steps, `3600.0` days), reusing validated 3D Egg reference from `reports\egg_gpsnet_123\trajectories.npz` (zero 3D simulation cost; no 100-realization sweep).
- **GPSNet Surrogate**: `EGG_15_EDGES` (`12` nodes, `15` edges, `nc=10`, `150` cells).
- **Core Solver Integrity (R3)**: All 10 SHA-256-tracked core files match baseline: **`True`**.
- **Completion Status (`Failure == False`)**:
  - Uncalibrated GPSNet: `Failure=False`, steps=`123/123`, mass-balance `(W=3.271e-11, O=1.725e-11)`
  - Baseline (pv/WI/T L2): `Failure=False`, steps=`123/123`, mass-balance `(W=5.246e-10, O=2.357e-10)`
  - Joint (pv/WI/T + SWOF + Huber + fw + Tikhonov): `Failure=False`, steps=`123/123`, mass-balance `(W=1.375e-13, O=6.328e-14)`
  - Dirty-Data Stress: Plain L2: `Failure=False`, steps=`123/123`, mass-balance `(W=3.163e-09, O=1.510e-09)`
  - Dirty-Data Stress: Robust (Huber + fw + Tikhonov + SWOF): `Failure=False`, steps=`123/123`, mass-balance `(W=1.826e-08, O=8.877e-09)`
- **Runtime Summary** (total wall-clock = **`262.62 s`** = `4.38 min`):
  - Uncalibrated forward: `1.82 s`
  - Baseline `pv`/`WI`/`T` L2 calibration (`41` evals, `35` iters): **`59.46 s`** (misfit drop `99.33%`)
  - Joint `pv`/`WI`/`T` + `SWOF` Robust calibration (`39` evals, `35` iters): **`59.92 s`** (data misfit drop `99.18%`)

## 2. Clean 123-Step Field Accuracy: Uncalibrated vs Baseline vs Joint Robust+SWOF

| Series | Unit | Uncal RMSE | Baseline L2 RMSE | Joint Robust+SWOF RMSE | Ref CumVol [m3] | Baseline CumVol RelErr | Joint CumVol RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FOPR | m3/day | 58.715 | 8.750 | 5.557 | 496432.1 | +0.25% | +1.12% |
| FWPR | m3/day | 148.419 | 8.733 | 5.478 | 1793166.3 | -0.07% | -0.31% |
| FWCT | frac | 0.162 | 0.014 | 0.009 | N/A | N/A | N/A |
| FWIR | m3/day | 147.056 | 0.000 | 0.000 | 2289600.0 | +0.00% | +0.00% |
| mean_inj_bhp | bar | 12.837 | 0.821 | 0.811 | N/A | N/A | N/A |
| mean_prod_bhp | bar | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |

## 3. Joint Calibrated `SWOF` RelPerm Endpoints & Structural Summary

| Parameter | Initial | Joint Calibrated | Multiplier |
| :--- | :---: | :---: | :---: |
| `swcr` | 0.20000 | 0.03884 | 0.1942x |
| `sowcr` | 0.15000 | 0.06938 | 0.4626x |
| `krw` | 0.74939 | 1.21060 | 1.6154x |
| `kro` | 0.80000 | 1.29580 | 1.6197x |

## 4. Dirty-Data Stress Comparison (Evaluated on Clean Held-Out 3D Egg Reference)

Corrupted observations injected with seed `2026`: `20%` random `NaN`s (`qWs=290`, `qOs=316`, `bhp=306`, `fw_prod=94`), Gaussian noise, and `8%` large outlier spikes (`340` spikes at `5x-10x` scale).

| Clean Held-Out Metric | Unit | Dirty Plain L2 RMSE | Dirty Robust (Huber+fw+Tikhonov+SWOF) RMSE | Dirty L2 CumVol RelErr | Dirty Robust CumVol RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FOPR | m3/day | 35.449 | 13.662 | +18.01% | -0.77% |
| FWPR | m3/day | 35.437 | 11.560 | -4.99% | -1.59% |
| FWCT | frac | 0.056 | 0.015 | N/A | N/A |
| FWIR | m3/day | 0.000 | 15.868 | +0.00% | -1.41% |
| mean_inj_bhp | bar | 1.275 | 2.163 | N/A | N/A |

- **Clean Held-Out Rate+BHP L2 Mismatch**: Dirty Plain L2 = `2.512388e-02`, Dirty Robust = `2.495689e-02`.

## 5. Generated Artifacts & Plots

- `plots/field_rates_watercut_bhp.png`
- `plots/producers_watercut.png`
- `plots/producers_qo.png`
- `plots/producers_qw.png`
- `plots/dirty_data_stress_comparison.png`
- `plots/calibration_convergence.png`
- `plots/calibrated_parameters_and_relperm.png`
- `metrics.json`, `calibrated_parameters.csv`, `calibration_history.csv`, `trajectories.npz`
