# Egg Model Online Closed-Loop Reservoir Management (CLRM) Report

## 1. Executive Summary

- **Held-Out Twin Truth**: `PERM71_ECL` (ensemble index `70`, split=`test`, `truth_in_train=False`, simulation mode=`3d`).
- **Closed-Loop Architecture**: `20`-member GPSNet prior ensemble (`source=egg_3d_perm`), `4` online Subspace ES-MDA assimilation + Multi-RHS adjoint MPC cycles at `cycle_periods=[0, 1, 3, 6, 9]` (`n_mda=4`, `rtps_alpha=0.10`, `use_localization=True`, `risk_aversion=0.25`).
- **Realized NPV Comparison**: `clrm_mpc` achieves `$38.887M` (vs `det_nominal` `$34.675M` [+12.15%], `robust_adjoint_cvar` `$38.363M` [+1.37%], `robust_enopt` `$36.413M`).
- **Assimilation & Out-of-Sample Forecast Skill**: Mean data mismatch dropped from `9.659` to `3.100`, and post-assimilation out-of-sample unseen-cycle prediction error dropped by `37.96%` (`6.665` -> `4.135`).
- **Constraint & Safety Compliance**: `max_fwct_early=0.7981 <= 0.85`, `max_inj_bhp_bar=412.87 <= 420.00 bar`, `max_period_inj_m3d=636.00 <= 636.00 m3/d`, `all_feasible=True`.
- **Runtime & Core Integrity**: CLRM wall-clock time `3519.9s` | All 10 SHA-256 core files match: `True`.

## 2. Experimental Setup & Core Integrity

- **Deck & Permeability Set**: `D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA` (`123` steps / `3,600` days; `12 x 300 d` periods; `8` injectors `[0, 150] m3/d`, `sum <= 636 m3/d`; producers fixed at `395 bar`).
- **Economics**: `oil_price=$126/m3`, `water_prod_cost=$19/m3`, `water_inj_cost=$6/m3`, `discount_factor=0.10/yr`.
- **Synthetic Observations**: Channels `['prod_qo', 'prod_qw', 'inj_bhp']`, `step_stride=10`, `sigma_qo=12.0 m3/d` (+`6.0%`), `sigma_qw=12.0 m3/d` (+`6.0%`), `sigma_bhp=5.0 bar`, total cumulative scalar observations `n_obs_cum=208`.

## 3. Cycle-by-Cycle Assimilation & Prediction Diagnostics

| Cycle | Periods | Time [d] | Obs (Cycle / Cum) | Prior Forecast Err | Assim Forecast Err | Forecast Delta | Prior Misfit | Post Misfit | Spread (Prior -> Post) | MPC Mean NPV [M USD] | MPC Feas | MPC Time [s] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | P0..P0 | 0..300 | 32 / 32 | 9.659 | 9.659 | 0.0% (base) | 9.659 | 2.412 | 0.365 -> 0.278 | $22.807M | True | 165.4 |
| 1 | P1..P2 | 300..900 | 32 / 64 | 15.548 | 10.266 | +34.0% | 12.604 | 3.785 | 0.365 -> 0.225 | $3.645M | True | 308.6 |
| 2 | P3..P5 | 900..1800 | 48 / 112 | 8.944 | 4.117 | +54.0% | 11.035 | 3.808 | 0.365 -> 0.235 | $0.003M | True | 858.9 |
| 3 | P6..P8 | 1800..2700 | 48 / 160 | 1.323 | 1.320 | +0.2% | 8.122 | 3.100 | 0.365 -> 0.233 | $0.007M | True | 313.5 |
| 4 | P9..P11 | 2700..3600 | 48 / 208 | 0.846 | 0.837 | +1.0% | - | - | - | - | - | - |

![Assimilation Mismatch and Spread](plots/03_assimilation_mismatch_and_param_spread.png)
![Forward Prediction Improvement](plots/04_forward_prediction_improvement.png)

## 4. Closed-Loop vs Open-Loop Performance on Held-Out 3D Egg

| Policy | Mode | Disc NPV [M USD] | Undisc NPV [M USD] | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Max Inj BHP [bar] | Max Period Inj [m3/d] | Feasible | vs Det Nominal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Open-Loop Det Nominal | open_loop | $34.675M | $38.750M | 376,586 | 256,815 | 0.6653 | 0.5612 | 416.51 | 636.00 | True | +0.00% |
| Open-Loop Robust CVaR | open_loop | $38.363M | $42.077M | 411,338 | 291,072 | 0.7899 | 0.7879 | 412.87 | 636.00 | True | +10.64% |
| Open-Loop Robust EnOpt | open_loop | $36.413M | $41.213M | 410,545 | 322,083 | 0.7739 | 0.8234 | 411.58 | 636.00 | True | +5.01% |
| Closed-Loop MPC (ES-MDA) | closed_loop | $38.887M | $42.638M | 404,785 | 237,232 | 0.7981 | 0.6173 | 412.87 | 636.00 | True | +12.15% |

![CLRM vs Open-Loop NPV and Cashflow](plots/01_clrm_vs_openloop_npv_and_cashflow.png)
![Field Rates and WCT Redline](plots/02_field_rates_and_wct_redline.png)

## 5. Control Schedule Adaptation

Closed-loop MPC starts Period 0 from the risk-averse open-loop prior (`robust_adjoint_cvar`) and re-optimizes remaining-horizon injector rates at `t = 300, 900, 1800, 2700 d` as ES-MDA assimilates true well rates and injector BHPs.

![CLRM Adaptive Injector Schedules](plots/05_clrm_adaptive_injector_schedules.png)

## 6. Core Solver Verification

All 10 SHA-256-tracked core solver files match baseline: **`True`**.

| File | Expected SHA-256 | Actual SHA-256 | Match |
| :--- | :--- | :--- | :---: |
| `pymrst/ad/adi.py` | `B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C` | `B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C` | True |
| `pymrst/ad/adjoint.py` | `E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127` | `E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127` | True |
| `pymrst/ad/fluid.py` | `BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E` | `BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E` | True |
| `pymrst/ad/oilwater.py` | `28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB` | `28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB` | True |
| `pymrst/ad/operators.py` | `AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34` | `AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34` | True |
| `pymrst/ad/solver.py` | `1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563` | `1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563` | True |
| `pymrst/ad/__init__.py` | `F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0` | `F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0` | True |
| `pymrst/network/gpsnet.py` | `9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C` | `9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C` | True |
| `pymrst/network/network.py` | `30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23` | `30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23` | True |
| `pymrst/network/__init__.py` | `17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1` | `17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1` | True |

## 7. Generated Plots

- `plots/01_clrm_vs_openloop_npv_and_cashflow.png`
- `plots/02_field_rates_and_wct_redline.png`
- `plots/03_assimilation_mismatch_and_param_spread.png`
- `plots/04_forward_prediction_improvement.png`
- `plots/05_clrm_adaptive_injector_schedules.png`
