# Egg Model Multi-Realization Robust Waterflooding Optimization Report

## 1. Executive Summary

- **Ensemble & Split**: `100` Egg realizations (`source=egg_3d_perm`), stratified into `20` training and `80` out-of-sample held-out realizations (`seed=123`).
- **Risk Formulation**: Lower-tail NPV CVaR (`alpha=0.15`, `risk_aversion=0.50`) with early-window field water-cut redline `FWCT(<= 1800 d) <= 0.85`, injector box `[0, 150] m3/d`, field capacity `<= 636 m3/d`, and BHP safety ceiling `420 bar`.
- **Winning Robust Adjoint (`robust_adjoint_cvar`) vs Deterministic Nominal (`det_nominal`) on 80 Held-Out Realizations**: Mean NPV `$43.307M` vs `$43.013M`, CVaR_0.15 NPV `$40.922M` vs `$38.621M`, P10 NPV `$41.637M` vs `$39.444M`, early-WCT exceedance probability `0.00%` vs `6.25%`.
- **Gradient-Free EnOpt (`robust_enopt`) on Held-Out**: Mean NPV `$42.482M`, CVaR_0.15 NPV `$40.103M`, early-WCT exceedance `0.00%`.
- **Core Solver Verification**: All 10 SHA-256-tracked core files match baseline: `True`.

## 2. Multi-Realization Geological Ensemble & Split (R1)

- **3D Rock Grounding**: Each realization scales the calibrated `EGG_15_EDGES` GPSNet surrogate using exact 3D Peaceman `WI` ratios and 40 m directional interwell corridor longitudinal-binned harmonic permeability (`alpha_T`) and sweep heterogeneity (`alpha_pv`).
- **Total Realizations**: `100` | **Train**: `20` | **Held-Out**: `80`.
- **Representative 3D Validation Models (ranked by `det_nominal` GPSNet NPV)**:

| Quantile | Realization ID | Index | GPSNet Det Nominal NPV [M USD] | Perm INC |
| :--- | :--- | :---: | :---: | :--- |
| Nominal | Nominal | -1 | $43.727M | `mDARCY.INC (Nominal)` |
| P10 | PERM71_ECL | 70 | $39.188M | `PERM71_ECL.INC` |
| P50 | PERM100_ECL | 99 | $43.565M | `PERM100_ECL.INC` |
| P90 | PERM40_ECL | 39 | $45.781M | `PERM40_ECL.INC` |

## 3. Training Convergence & Feasibility

| Optimizer | Training Risk Obj [M USD] | Feasible | Max WCT Viol | Evals | Wall Time [s] | Max Inj BHP [bar] | Max Period Inj [m3/d] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Robust Adjoint Mean-CVaR | $42.189M | True | -4.4795e-03 | 44 | 188.2 | 420.00 | 636.00 |
| Robust Adjoint Pure CVaR | $41.549M | True | -2.7880e-03 | 47 | 203.7 | 420.00 | 636.00 |
| Robust EnOpt (Mean-CVaR) | $41.224M | True | -3.0062e-02 | 1649 | 2741.2 | 420.00 | 636.00 |

![Training Convergence](plots/04_robust_opt_convergence.png)
![Policy Schedules](plots/05_policy_schedule_comparison.png)

## 4. Out-of-Sample Held-Out Risk-Control Comparison

| Policy | Mean NPV [M USD] | Std NPV [M USD] | P10 NPV [M USD] | P50 NPV [M USD] | P90 NPV [M USD] | CVaR NPV [M USD] | WCT Exceed Prob | Mean Max FWCT | CVaR Max FWCT | Worst FWCT | Max BHP [bar] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Base (79.5 m3/d) | $25.029M | $2.465M | $22.096M | $25.022M | $28.414M | $21.135M | 100.00% | 0.9249 | 0.9423 | 0.9468 | 420.00 |
| Det Nominal (Phase 1 WCT-Opt) | $43.013M | $2.389M | $39.444M | $43.554M | $45.793M | $38.621M | 6.25% | 0.7892 | 0.8473 | 0.8625 | 420.00 |
| Robust Adjoint Mean-CVaR | $43.453M | $1.410M | $41.863M | $43.692M | $45.115M | $41.145M | 5.00% | 0.7951 | 0.8477 | 0.8737 | 420.00 |
| Robust Adjoint Pure CVaR | $43.307M | $1.503M | $41.637M | $43.429M | $45.188M | $40.922M | 0.00% | 0.7806 | 0.8357 | 0.8470 | 420.00 |
| Robust EnOpt (Mean-CVaR) | $42.482M | $1.436M | $40.775M | $42.563M | $44.230M | $40.103M | 0.00% | 0.7357 | 0.8072 | 0.8179 | 420.00 |

![Held-Out CDF and Boxplot](plots/01_heldout_npv_cdf_and_boxplot.png)
![Tail Risk CVaR vs Mean](plots/02_tail_risk_cvar_vs_mean.png)
![Early WCT Risk Envelopes](plots/03_early_wct_risk_envelopes.png)

## 5. 3D Fine-Scale Egg Transfer Validation (Nominal, P10, P50, P90)

| Quantile | Realization | Policy | 3D Disc NPV [M USD] | 3D Undisc NPV [M USD] | Cum Oil [m3] | Cum Water [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Max BHP [bar] | Runtime [s] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | Nominal | Det Nominal (Phase 1 WCT-Opt) | $40.884M | $45.003M | 419,670 | 213,688 | 0.7352 | 0.6870 | 420.00 | 847.2 |
| Nominal | Nominal | Robust Adjoint Pure CVaR | $38.598M | $42.241M | 412,417 | 289,970 | 0.8049 | 0.7910 | 420.00 | 1150.6 |
| Nominal | Nominal | Robust EnOpt (Mean-CVaR) | $37.924M | $42.985M | 422,761 | 309,853 | 0.7082 | 0.8605 | 420.00 | 1260.0 |
| P10 | PERM71_ECL | Det Nominal (Phase 1 WCT-Opt) | $34.675M | $38.750M | 376,586 | 256,815 | 0.6653 | 0.5612 | 416.51 | 1107.5 |
| P10 | PERM71_ECL | Robust Adjoint Pure CVaR | $38.363M | $42.077M | 411,338 | 291,072 | 0.7899 | 0.7879 | 412.87 | 1160.4 |
| P10 | PERM71_ECL | Robust EnOpt (Mean-CVaR) | $36.413M | $41.213M | 410,545 | 322,083 | 0.7739 | 0.8234 | 411.58 | 1222.8 |
| P50 | PERM100_ECL | Det Nominal (Phase 1 WCT-Opt) | $38.901M | $42.813M | 404,595 | 228,782 | 0.7543 | 0.7078 | 420.00 | 1093.5 |
| P50 | PERM100_ECL | Robust Adjoint Pure CVaR | $40.191M | $44.322M | 426,774 | 275,635 | 0.7321 | 0.8153 | 417.36 | 1205.7 |
| P50 | PERM100_ECL | Robust EnOpt (Mean-CVaR) | $38.466M | $43.108M | 423,609 | 309,006 | 0.7639 | 0.8624 | 415.43 | 1273.6 |
| P90 | PERM40_ECL | Det Nominal (Phase 1 WCT-Opt) | $40.533M | $44.654M | 417,222 | 216,157 | 0.7900 | 0.7246 | 420.00 | 9031.9 |
| P90 | PERM40_ECL | Robust Adjoint Pure CVaR | $38.644M | $42.421M | 413,669 | 288,740 | 0.8104 | 0.7978 | 415.55 | 1173.3 |
| P90 | PERM40_ECL | Robust EnOpt (Mean-CVaR) | $36.646M | $41.846M | 414,904 | 317,716 | 0.7045 | 0.8521 | 414.72 | 1214.7 |

![3D P10 P50 P90 Validation](plots/06_3d_p10_p50_p90_validation.png)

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
