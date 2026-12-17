# Phase 2 Item (3) Report: Time-Varying WI(t)/T(t) Interventions & Well Conversion

## 1. Executive Summary

- **Surrogate & Horizon**: Calibrated Egg GPSNet (`150` cells, `15` edges, `123` steps / `3,600` days); wall-clock runtime = **`462.75 s`**.
- **Core Integrity**: All 10 SHA-256 locked solver files unchanged: **`True`**.
- **Economics**: `$126/m3` oil, `$19/m3` water prod, `$6/m3` water inj, `10%/yr` discount; CAPEX = `$250k`/edge gel plugging, `$150k`/well acidizing, `$400k`/well conversion.

## 2. Egg 123-Step Policy Comparison

| Policy | Gross NPV [M USD] | CAPEX [M USD] | Net NPV [M USD] | vs Uniform | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | Conversions | Shut-Ins | MB RelErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| uniform_baseline | $23.320M | $0.000M | **$23.320M** | +0.00% | 494,523 | 1,795,074 | 0.9266 | none | none | 2.07e-10 |
| rate_opt_only | $43.126M | $0.000M | **$43.126M** | +84.94% | 454,716 | 259,083 | 0.8263 | none | none | 4.17e-13 |
| rate_opt_plus_shutin | $47.248M | $0.000M | **$47.248M** | +102.61% | 479,744 | 170,986 | 0.8308 | none | PROD1@690d;PROD2@1260d;PROD3@1920d;PROD4@780d | 4.50e-13 |
| rate_opt_plus_conversion | $45.812M | $0.297M | **$45.515M** | +95.18% | 469,978 | 185,830 | 0.7366 | PROD2@1140d | none | 1.33e-11 |
| joint_rate_T_WI | $43.955M | $0.305M | **$43.650M** | +87.18% | 458,318 | 231,579 | 0.7661 | none | none | 4.06e-11 |
| full_integrated | $47.351M | $0.387M | **$46.963M** | +101.39% | 478,348 | 162,287 | 0.8211 | PROD2@1140d | PROD1@690d;PROD3@1980d;PROD4@810d | 3.32e-13 |

## 3. Producer-to-Injector Conversion Screening

| Candidate | Gross NPV [M USD] | Net NPV [M USD] | Max FWCT (<=1800d) | Feasible |
| :--- | :---: | :---: | :---: | :---: |
| no_conv | $43.126M | $43.126M | 0.8263 | True |
| PROD1@1170d | $45.383M | $45.086M | 0.7200 | True |
| PROD2@1170d | $45.812M | $45.515M | 0.7366 | True |
| PROD4@1170d | $43.991M | $43.694M | 0.8171 | True |
| PROD2@1800d | $45.094M | $44.842M | 0.8257 | True |

## 4. 2D Fine-Grid Physical Transfer Check (15x9 Heterogeneous Thief Streak)

- **2D Baseline**: Net NPV = `$7.912M`, Cum Oil = `77,188 m3`, Cum Water = `21,938 m3`.
- **2D + Transferred Interventions (`T(t)` + `WI(t)` + Conversion)**: Gross NPV = `$9.835M`, CAPEX = `$0.370M`, **Net NPV = `$9.465M`**, Cum Oil = `92,776 m3`, Cum Water = `4,236 m3`, Mass-Balance RelErr = `3.31e-12`.

## 5. Generated Artifacts & Plots

- `plots/01_npv_and_capex_comparison.png`
- `plots/02_field_rates_wct_redline.png`
- `plots/03_time_varying_T_WI_interventions.png`
- `plots/04_conversion_and_finegrid_transfer.png`
- `policy_comparison.csv`, `intervention_schedule.csv`, `metrics.json`
