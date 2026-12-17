# Egg Model 10-Year NPV & Water-Cut Control Optimization Report (`EGG_15_EDGES` GPSNet + 3D Validation)

## 1. Executive Summary & Experimental Design

- **Reservoir & Surrogate**: Egg Model (`18,553` active cells, `123` steps / `3,600` days) & calibrated `EGG_15_EDGES` GPSNet (`150` cells, `42` calibrated `pv`/`WI`/`T` parameters from `reports/egg_gpsnet_123/calibrated_parameters.csv`).
- **Controls (`96` variables)**: `8` water injectors' rates ONLY (`[0, 150] m3/d`), `12` periods of `300 d` each; producers fixed at `395 bar` (plus reactive high-WCT shut-in where noted); capacity cap `sum(q_inj) <= 636 m3/d`, safety ceiling `420 bar`.
- **Egg Classic Economics**: `oil_price = 126.0 USD/m3`, `water_prod_cost = 19.0 USD/m3`, `water_inj_cost = 6.0 USD/m3`, **discount rate = `10%/yr`**.
- **Breakthrough Window Water-Cut Redline**: `FWCT(t <= 1800 d) <= 0.85` (periods `0..5`, steps `0..62`).
- **Non-Destructive GPSNet Acceleration (`pymrst/opt/fast_oilwater.py`)**:
  - Calibrated 123-step forward runtime: **`1.251 s`** vs `75.82 s` sparse ADI (**`60.63x`** speedup) and `1172.03 s` 3D Egg (**`937.2x`** speedup).
  - Exact equivalence against `trajectories.npz`: `max |qOs diff| = 4.033e-17 m3/s`, `max |qWs diff| = 2.602e-18 m3/s`, `max |bhp diff| = 7.451e-14 bar`.
- **Core Solver Integrity**: All 10 SHA-256-tracked files in `pymrst/ad/*.py` & `pymrst/network/*.py` match baseline hashes: **`True`**.

## 2. Strategy Comparison on Calibrated GPSNet (Full 10 Years)

| Case | Discounted NPV [M USD] | Gain vs Base | Undisc NPV [M USD] | Cum Oil [m3] | Cum Water Prod [m3] | Cum Inj [m3] | WOR | Max FWCT (<=1800d) | FWCT @ 3600d | Shut-Ins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Case 1: Uniform Base (79.5 m3/d) | $23.320M | +0.00% | $14.466M | 494,523 | 1,795,074 | 2,289,600 | 3.63 | 0.9266 | 0.9676 | None |
| Case 2: Reactive Shut-In Base (WCT>=0.85) | $40.215M | +72.45% | $44.926M | 461,507 | 418,150 | 879,900 | 0.91 | 0.8113 | 0.0000 | PROD1@840d, PROD2@1080d, PROD3@2310d, PROD4@1230d |
| Case 3b: Unconstrained (sum q=636) | $29.967M | +28.50% | $22.986M | 551,145 | 1,726,047 | 2,277,189 | 3.13 | 0.9284 | 0.9660 | None |
| Case 3a: Unconstrained (sum q<=636) | $41.703M | +78.83% | $47.974M | 453,129 | 256,080 | 709,164 | 0.57 | 0.6641 | 0.8228 | None |
| Case 4: ALM + unitBoxBFGS (FWCT<=0.85) | $42.492M | +82.21% | $47.862M | 455,832 | 273,526 | 729,308 | 0.60 | 0.7459 | 0.8430 | None |
| Case 5: KS + Multi-RHS SLSQP (FWCT<=0.85) | $43.727M | +87.51% | $48.461M | 443,412 | 189,942 | 633,296 | 0.43 | 0.7900 | 0.8288 | None |
| Case 6: Combined Opt + Reactive Shut-In | $47.337M | +102.99% | $53.760M | 481,827 | 162,367 | 644,138 | 0.34 | 0.7400 | 0.8268 | PROD1@720d, PROD2@1560d, PROD4@750d |

## 3. Dual Nonlinear Solver Comparison: ALM + `unitBoxBFGS` vs KS + Multi-RHS `SLSQP`

| Solver | Feasible (max FWCT<=0.85) | Max 5-yr FWCT | Max Viol | Discounted NPV [M USD] | Evals (Fwd+Adj) | Wall Time [s] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Case 4: ALM + unitBoxBFGS (scalar adjoint) | True | 0.7459 | -1.0409e-01 | $42.492M | 46 | 63.25 |
| Case 5: KS + Multi-RHS SLSQP (2-stage beta) | True | 0.7900 | -6.0047e-02 | $43.727M | 87 | 115.30 |

## 4. 15-Edge Interwell Channeling & Profile-Control Adjoint Diagnostics

Negative `dNPV / d(ln T_e)` flags early water-breakthrough thief conduits where conformance control / profile modification improves NPV.

| Rank | Edge | Cum Water Base [m3] | Cum Oil Base [m3] | BT Day (50% WCT) | dNPV/d(ln T_e) [USD] | dFOPT/d(ln T_e) [m3] | dFWPT/d(ln T_e) [m3] | Role |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Edge_13 (INJECT7->PROD4) | 176,214 | 76,059 | 1050 d | -1,543,411 | -16,197 | +16,200 | Thief / Profile-Control Target |
| 2 | Edge_08 (INJECT4->PROD4) | 0 | 675 | >3600 d | -866,759 | -8,920 | +8,922 | Thief / Profile-Control Target |
| 3 | Edge_03 (INJECT3->PROD1) | 216,553 | 59,735 | 690 d | -412,955 | -4,001 | +4,002 | Thief / Profile-Control Target |
| 4 | Edge_06 (INJECT4->PROD2) | 411,623 | 133,570 | 570 d | -271,979 | -4,826 | +4,834 | Thief / Profile-Control Target |
| 5 | Edge_05 (INJECT4->PROD1) | 0 | 0 | >3600 d | -176,256 | -1,951 | +1,952 | Thief / Profile-Control Target |
| 6 | Edge_11 (INJECT6->PROD3) | 227,726 | 58,472 | 630 d | +78 | +0 | +1 | Neutral / Minor Sensitivity |
| 7 | Edge_00 (INJECT1->PROD1) | 244,573 | 41,626 | 450 d | +80 | +0 | +0 | Neutral / Minor Sensitivity |
| 8 | Edge_14 (INJECT8->PROD4) | 230,118 | 56,081 | 600 d | +148 | +1 | +0 | Neutral / Minor Sensitivity |
| 9 | Edge_02 (INJECT2->PROD2) | 256,167 | 37,605 | 360 d | +63,139 | +970 | -969 | Beneficial Oil-Sweep Channel |
| 10 | Edge_09 (INJECT5->PROD2) | 271,114 | 26,559 | 180 d | +196,040 | +3,011 | -3,011 | Beneficial Oil-Sweep Channel |
| 11 | Edge_01 (INJECT2->PROD1) | 0 | 0 | >3600 d | +208,130 | +2,804 | -2,804 | Beneficial Oil-Sweep Channel |
| 12 | Edge_10 (INJECT5->PROD4) | 0 | 47 | >3600 d | +376,705 | +4,626 | -4,626 | Beneficial Oil-Sweep Channel |
| 13 | Edge_04 (INJECT3->PROD3) | 0 | 9,910 | >3600 d | +614,107 | +5,643 | -5,643 | Beneficial Oil-Sweep Channel |
| 14 | Edge_07 (INJECT4->PROD3) | 0 | 3,410 | >3600 d | +940,956 | +7,901 | -7,899 | Beneficial Oil-Sweep Channel |
| 15 | Edge_12 (INJECT7->PROD3) | 0 | 33,924 | >3600 d | +1,632,332 | +16,507 | -16,508 | Beneficial Oil-Sweep Channel |

## 5. 3D Fine-Scale Egg Model (`18,553` Cells) Transfer Validation

| Case | Model | Discounted NPV [M USD] | NPV Gain vs Base | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Shut-Ins | Runtime [s] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| Case 1: Uniform Base | GPSNet | $23.320M | +0.00% | 494,523 | 1,795,074 | 0.9266 | 0.9676 | None | 1.25 |
| Case 1: Uniform Base | **3D Egg** | **$23.978M** | **+0.00%** | 496,432 | 1,793,166 | 0.9297 | 0.9749 | None | 1172.0 |
| Case 2: Reactive Shut-In (RC) | GPSNet | $40.215M | +72.45% | 461,507 | 418,150 | 0.8113 | 0.0000 | PROD1@840d, PROD2@1080d, PROD3@2310d, PROD4@1230d | 1.25 |
| Case 2: Reactive Shut-In (RC) | **3D Egg** | **$38.086M** | **+58.84%** | 430,481 | 405,027 | 0.8551 | 0.0000 | PROD1@930d, PROD2@1290d, PROD3@1470d, PROD4@1260d | 2035.2 |
| WCT-Constrained Proactive Opt | GPSNet | $43.727M | +87.51% | 443,412 | 189,942 | 0.7900 | 0.8288 | None | 1.25 |
| WCT-Constrained Proactive Opt | **3D Egg** | **$40.884M** | **+70.51%** | 419,670 | 213,688 | 0.7352 | 0.6870 | None | 847.2 |
| Case 6: Combined Opt + RC | GPSNet | $47.337M | +102.99% | 481,827 | 162,367 | 0.7400 | 0.8268 | PROD1@720d, PROD2@1560d, PROD4@750d | 1.25 |
| Case 6: Combined Opt + RC | **3D Egg** | **$42.847M** | **+78.69%** | 440,196 | 206,006 | 0.7611 | 0.6847 | PROD1@750d, PROD4@930d | 834.0 |
