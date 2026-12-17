# Phase 3 Item (2) Report: Hybrid GPSNet + Residual MLP & LLM Advisor

## 1. Executive Summary

- **Architecture**: Differentiable 5-member `HybridResidualEnsemble` (`tanh` 2-hidden-layer MLP + smooth physical projection) trained on **4 cached 3D Egg schedules** (`uniform_base, reactive_shutin, wct_opt, robust_cvar`) and blind-tested on **2 unseen 3D schedules** (`robust_enopt, case6_combined`).
- **Wall-Clock Runtime & Core Integrity**: `118.48 s` | All 10 SHA-256 locked solver files unchanged: **`True`**.

## 2. Unseen 3D Egg Cross-Schedule Blind Test: Pure Physics vs Pure Black-Box NN vs Hybrid

| Blind Regime | Model | FOPR RMSE [m3/d] | FWPR RMSE [m3/d] | FWCT RMSE | Inj BHP RMSE [bar] | Cum Oil Err | NPV Err | Phys Violations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| robust_enopt | pure_gpsnet | 22.23 | 22.21 | 0.1073 | 0.90 | +3.31% | +7.28% | 0 |
| robust_enopt | blackbox_nn | 68.04 | 45.59 | 0.3621 | 1.28 | -4.23% | -3.16% | 0 |
| robust_enopt | hybrid_gpsnet | 21.82 | 21.58 | 0.1090 | 0.86 | -0.12% | +4.03% | 0 |
| case6_combined | pure_gpsnet | 29.21 | 30.20 | 0.1702 | 5.79 | +9.46% | +10.48% | 0 |
| case6_combined | blackbox_nn | 73.95 | 44.20 | 0.1961 | 6.60 | -34.18% | -40.94% | 0 |
| case6_combined | hybrid_gpsnet | 26.99 | 29.40 | 0.1984 | 5.85 | +4.87% | +6.17% | 0 |

## 3. Hybrid-Adjoint Optimization & 2D Heterogeneous Transfer Gap Check

- **Egg 123-Step Hybrid-Adjoint KS-SLSQP**: Optimal Hybrid Net NPV = **`$42.286M`**, `max_fwct_early = 0.8442 <= 0.85`, `feasible=True` (Pure GPSNet opt = `$42.839M`).
- **2D Heterogeneous Held-Out Prediction (`12x8`)**: Coarse GPSNet `FOPR RMSE = 8.60 m3/d` vs **Hybrid GPSNet `FOPR RMSE = 1.86 m3/d`**; `FWCT RMSE`: `0.0907` -> **`0.0150`**.
- **2D Optimization Surrogate-to-Truth NPV Gap (`|Surr - 2D True|`)**: Pure GPSNet Opt gap = `$1.004M` (2D True = `$8.382M`) vs **Hybrid Opt gap = `$0.482M`** (2D True = `$8.362M`).

## 4. Residual Anomaly Radar & 3-Tier LLM Advisor

- Detected **`10`** sustained anomaly windows across flagged wells `['INJECT5', 'PROD1', 'PROD2', 'PROD3']` (`high_severity=6`).
- Structured packet exported to `diagnosis_packet.json`; offline zero-hallucination brief exported to `FIELD_ADVISOR_BRIEF.md`.

## 5. Generated Plots & Artifacts

- `plots/01_egg_blind_test_3way_comparison.png`
- `plots/02_hybrid_metrics_and_uncertainty.png`
- `plots/03_hybrid_adjoint_opt_and_2d_transfer.png`
- `plots/04_anomaly_radar_diagnosis.png`
- `blind_test_comparison.csv`, `hybrid_weights.npz`, `diagnosis_packet.json`, `FIELD_ADVISOR_BRIEF.md`, `metrics.json`
