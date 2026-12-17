# Full-Horizon Egg Model Evaluation: `pymrst` `EGG_15_EDGES` GPSNet vs 3D Fine-Scale Reference

## 1. Executive Summary & Simulation Completion

- **Deck**: `D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA` (`123` steps, `3600.0` days total)
- **3D Fine-Scale Egg**: `18,553` active cells, `59,205` faces, `8` water injectors (`INJECT1`..`INJECT8`), `4` producers (`PROD1`..`PROD4`), `Failure == False` (reused cache: `False`)
- **GPSNet Surrogate**: `EGG_15_EDGES` (`12` nodes, `15` edges, `nc=10`, `150 ` cells, `42` calibration parameters: `15` `pv`, `12` `WI`, `15` `T`)
- **Completion Status**: 3D Egg `Failure=False`, GPSNet Uncalibrated `Failure=False`, GPSNet Calibrated `Failure=False`
- **Misfit Reduction**: `2.380489e-01` (uncalibrated) -> `1.405913e-03` (calibrated) (**99.41%** reduction; recomputed forward misfit `1.405913e-03`, diff `0.000e+00`)
- **Runtime & Speedup**:
  - 3D Egg forward (`t_3d_fwd_s`): **`1172.03 s`** (`19.53 min`)
  - GPSNet uncalibrated forward (`t_gps_uncal_fwd_s`): **`131.99 s`** -> **`8.88x` speedup**
  - GPSNet calibrated forward (`t_gps_cal_fwd_s`): **`75.82 s`** -> **`15.46x` speedup**
  - Discrete-adjoint calibration (`t_cal_s`): **`5639.05 s`** (`93.98 min`, `57` evaluations, `50` L-BFGS-B iterations; amortization = **`4.81`** 3D forward runs)
- **Core Solver Integrity (R3)**: All 10 files in `pymrst/ad/*.py` and `pymrst/network/*.py` match baseline SHA-256 hashes: **`True`**.

## 2. Physical & Solver Configuration Notes

- **3D Egg Initialization**: `EQUIL` hydrostatic equilibrium pressure & saturation with gravity ON (`[0, 0, 9.80665] m/s^2`), `tol_cnv=1e-3`, `tol_mb=1e-7`, `tol_well=1e-6`.
- **GPSNet Initialization**: Uniform `p0 = 400.0 bar`, `s0 = [0.1, 0.9]`, zero gravity (`grav_vec = [0, 0, 0]`), `tol_cnv=1e-6`, matching MRST `eggGPSNetAdjoint.m`.
- **Parameterization & Bounds**:
  - `porevolume` (`15` edge-lumped interior cell parameters, excluding well end-cells): `linear` scaling, `relative_limits=(0.01, 5.0)`.
  - `conntrans` (`12` per-well `WI` parameters): `log` scaling, `relative_limits=(0.001, 20.0)` with `uniform_limits=True` (box bounds `[0.001*min(WI_init), 20.0*max(WI_init)]`).
  - `transmissibility` (`15` edge-lumped face parameters): `log` scaling, `relative_limits=(0.001, 100.0)`.
- **Optimizer Termination**: `L-BFGS-B completed: STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`

## 3. Solver Statistics & Global Mass Balance

| Simulation | Failure | Steps | Newton Iters | Timestep Cuts | Forward Time [s] | Water MB RelErr | Oil MB RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3D Egg Reference | False | 123 | 428 | 0 | 1172.03 | 9.686e-13 | 5.621e-13 |
| GPSNet Uncalibrated | False | 123 | 533 | 0 | 131.99 | 3.271e-11 | 1.725e-11 |
| GPSNet Calibrated | False | 123 | 371 | 0 | 75.82 | 2.073e-10 | 9.355e-11 |

## 4. Field-Wide Accuracy Metrics (Uncalibrated vs Calibrated against 3D Egg)

| Series | Unit | Uncal RMSE | Cal RMSE | Uncal RMSE_tw | Cal RMSE_tw | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FOPR | m3/day | 58.715 | 9.565 | 56.404 | 9.671 | 33.586 | 7.208 | 496432.1 | -9.21% | -0.38% |
| FWPR | m3/day | 148.419 | 9.549 | 150.263 | 9.667 | 121.132 | 7.163 | 1793166.3 | -24.93% | +0.11% |
| FWCT | frac | 0.162 | 0.015 | 0.164 | 0.015 | 0.073 | 0.011 | N/A | N/A | N/A |
| FWIR | m3/day | 147.056 | 0.000 | 147.971 | 0.000 | 136.003 | 0.000 | 2289600.0 | -21.52% | +0.00% |
| mean_inj_bhp | bar | 12.837 | 0.805 | 12.887 | 0.442 | 12.810 | 0.361 | N/A | N/A | N/A |
| mean_prod_bhp | bar | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |

## 5. Per-Well Producer Accuracy (`PROD1`..`PROD4`)

| Well | Metric | Unit | Uncal RMSE | Cal RMSE | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PROD1 | qO | m3/day | 21.632 | 4.601 | 11.930 | 2.526 | 92215.3 | +30.62% | -4.04% |
| PROD1 | qW | m3/day | 25.944 | 4.542 | 17.545 | 2.677 | 391371.4 | -7.00% | +0.55% |
| PROD1 | WCT | frac | 0.185 | 0.027 | 0.085 | 0.012 | N/A | N/A | N/A |
| PROD1 | BHP | bar | 0.000 | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |
| PROD2 | qO | m3/day | 59.664 | 9.688 | 34.647 | 6.924 | 200586.7 | -54.62% | +0.12% |
| PROD2 | qW | m3/day | 178.027 | 7.547 | 168.778 | 4.860 | 932152.3 | -66.81% | +0.39% |
| PROD2 | WCT | frac | 0.216 | 0.025 | 0.104 | 0.017 | N/A | N/A | N/A |
| PROD2 | BHP | bar | 0.000 | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |
| PROD3 | qO | m3/day | 18.025 | 4.579 | 9.512 | 3.591 | 93238.0 | +27.45% | +7.83% |
| PROD3 | qW | m3/day | 41.961 | 6.329 | 35.041 | 4.452 | 196713.1 | +58.70% | -1.72% |
| PROD3 | WCT | frac | 0.109 | 0.053 | 0.048 | 0.040 | N/A | N/A | N/A |
| PROD3 | BHP | bar | 0.000 | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |
| PROD4 | qO | m3/day | 13.635 | 7.240 | 7.499 | 3.966 | 110392.2 | +9.05% | -5.19% |
| PROD4 | qW | m3/day | 32.764 | 5.014 | 27.795 | 2.797 | 272929.5 | +32.15% | -0.19% |
| PROD4 | WCT | frac | 0.078 | 0.042 | 0.030 | 0.022 | N/A | N/A | N/A |
| PROD4 | BHP | bar | 0.000 | 0.000 | 0.000 | 0.000 | N/A | N/A | N/A |

- **Producer Crossflow Check** (`qOs > 0` or `qWs > 0` at any step): 3D Egg = `0` events, GPSNet Uncalibrated = `0` events, GPSNet Calibrated = `0` events.

## 6. Per-Well Injector Accuracy (`INJECT1`..`INJECT8`) & 420 bar BHP Limit Check

Note: Water injectors have $q_O \equiv 0$, $V_{\text{ref},O} = 0$, and $WCT \equiv 1.0$; oil cumulative volume relative error is therefore `N/A`. Rate-target injectors can switch to `420 bar` BHP control if near-well pressure hits the upper BHP limit.

| Well | Metric | Unit | Uncal RMSE | Cal RMSE | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr | 3D/Uncal/Cal 420-bar Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| INJECT1 | qW | m3/day | 38.195 | 0.000 | 36.803 | 0.000 | 286200.0 | -46.46% | +0.00% | - |
| INJECT1 | BHP | bar | 13.899 | 1.132 | 13.726 | 0.665 | N/A | N/A | N/A | 0/123/0 |
| INJECT2 | qW | m3/day | 6.509 | 0.000 | 3.187 | 0.000 | 286200.0 | -4.10% | +0.00% | - |
| INJECT2 | BHP | bar | 13.684 | 0.678 | 13.522 | 0.356 | N/A | N/A | N/A | 0/38/0 |
| INJECT3 | qW | m3/day | 11.193 | 0.000 | 6.738 | 0.000 | 286200.0 | -8.64% | +0.00% | - |
| INJECT3 | BHP | bar | 13.023 | 0.932 | 12.957 | 0.636 | N/A | N/A | N/A | 0/55/0 |
| INJECT4 | qW | m3/day | 0.000 | 0.000 | 0.000 | 0.000 | 286200.0 | +0.00% | +0.00% | - |
| INJECT4 | BHP | bar | 7.259 | 1.478 | 7.096 | 0.688 | N/A | N/A | N/A | 0/0/0 |
| INJECT5 | qW | m3/day | 6.081 | 0.000 | 2.884 | 0.000 | 286200.0 | -3.72% | +0.00% | - |
| INJECT5 | BHP | bar | 14.007 | 0.614 | 13.832 | 0.364 | N/A | N/A | N/A | 0/36/0 |
| INJECT6 | qW | m3/day | 42.184 | 0.000 | 41.224 | 0.000 | 286200.0 | -52.09% | +0.00% | - |
| INJECT6 | BHP | bar | 14.387 | 0.865 | 14.246 | 0.476 | N/A | N/A | N/A | 0/123/0 |
| INJECT7 | qW | m3/day | 13.384 | 0.000 | 8.626 | 0.000 | 286200.0 | -10.99% | +0.00% | - |
| INJECT7 | BHP | bar | 13.337 | 1.149 | 13.273 | 0.528 | N/A | N/A | N/A | 0/63/0 |
| INJECT8 | qW | m3/day | 37.950 | 0.000 | 36.541 | 0.000 | 286200.0 | -46.14% | +0.00% | - |
| INJECT8 | BHP | bar | 14.013 | 0.909 | 13.854 | 0.534 | N/A | N/A | N/A | 0/123/0 |

## 7. Adjoint Calibration Convergence & Calibrated Parameters (`pv`, `T`, `WI`)

- **Iteration Trace Summary** (`50` iterations, `57` evaluations):

| Iter | Eval | Misfit | ||grad||_2 | ||grad||_inf | Cumul. Time [s] |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 1 | 2.380489e-01 | 1.1982e+00 | 7.4233e-01 | 136.33 |
| 12 | 14 | 1.138467e-02 | 7.2477e-02 | 3.5080e-02 | 1425.85 |
| 25 | 29 | 1.858484e-03 | 9.7449e-03 | 4.5616e-03 | 2878.80 |
| 38 | 44 | 1.543058e-03 | 4.1655e-03 | 1.5755e-03 | 4345.22 |
| 50 | 57 | 1.405913e-03 | 3.4291e-03 | 1.8473e-03 | 5639.05 |

### Parameter Summary Ranges & Multipliers (`cal / init`)

| Group | Count | Unit | Init Range [min, max] | Cal Range [min, max] | Multiplier Range [min, max] | Multiplier Mean / Median | At Lower / Upper Bound |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| porevolume | 15 | m3 | [6.333e+03, 6.333e+03] | [1.178e+03, 1.721e+04] | [0.1860x, 2.7179x] | 1.3509x / 1.3219x | 0 / 0 |
| conntrans | 12 | m3/(s*Pa) | [2.093e-11, 2.363e-10] | [1.498e-11, 1.194e-10] | [0.3352x, 1.6284x] | 0.7642x / 0.6373x | 0 / 0 |
| transmissibility | 15 | m3/(s*Pa) | [1.471e-11, 1.471e-11] | [5.769e-12, 7.684e-10] | [0.3922x, 52.2316x] | 16.3734x / 14.0945x | 0 / 0 |

## 8. Core Solver Verification (R3 SHA-256 Baseline Check)

Zero core solver files (`pymrst/ad/*.py` or `pymrst/network/*.py`) were modified. All 10 SHA-256 digests match the unmodified baseline exactly:

| File | Baseline SHA-256 | Current SHA-256 | Match |
| :--- | :--- | :--- | :---: |
| `pymrst/ad/adi.py` | `B35FC5EA4B82B335...` | `B35FC5EA4B82B335...` | True |
| `pymrst/ad/adjoint.py` | `E93D5A88948F793D...` | `E93D5A88948F793D...` | True |
| `pymrst/ad/fluid.py` | `BC09012BAAC91D41...` | `BC09012BAAC91D41...` | True |
| `pymrst/ad/oilwater.py` | `28F0BFDF0ECEAC84...` | `28F0BFDF0ECEAC84...` | True |
| `pymrst/ad/operators.py` | `AC4ACC2938BDB8A1...` | `AC4ACC2938BDB8A1...` | True |
| `pymrst/ad/solver.py` | `1FD0057FC25FFD20...` | `1FD0057FC25FFD20...` | True |
| `pymrst/ad/__init__.py` | `F1F9880C75E85A56...` | `F1F9880C75E85A56...` | True |
| `pymrst/network/gpsnet.py` | `9AF54E5A212F9697...` | `9AF54E5A212F9697...` | True |
| `pymrst/network/network.py` | `30F5EE279375B2EC...` | `30F5EE279375B2EC...` | True |
| `pymrst/network/__init__.py` | `17386035DD30FBDE...` | `17386035DD30FBDE...` | True |

## 9. Generated Plots & Artifacts

- `plots/field_rates_watercut_bhp.png`
- `plots/producers_qo.png`
- `plots/producers_qw.png`
- `plots/producers_watercut.png`
- `plots/producers_bhp.png`
- `plots/injectors_bhp.png`
- `plots/injectors_qw.png`
- `plots/calibration_convergence.png`
- `plots/calibrated_parameters.png`
- `metrics.json`, `calibration_history.csv`, `calibrated_parameters.csv`, `trajectories.npz`, `calibration_checkpoint.json`
