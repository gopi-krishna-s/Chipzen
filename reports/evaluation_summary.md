# ChipGuard AI — Model Evaluation Summary (Unseen Test Chips)

## Dataset Split (Strictly Disjoint Chip IDs)
- **Train**: 60 chips (16,939 rows)
- **Calibration (Conformal)**: 20 chips (5,503 rows)
- **Test (Unseen)**: 20 chips (5,310 rows)

## Regression Metrics
| Target | MAE | RMSE | R² |
| :--- | ---: | ---: | ---: |
| Health Score (0–100%) | 2.970 | 4.255 | 0.9776 |
| RUL (hours) | 11.82 | 22.59 | 0.9781 |

## Split Conformal Prediction (RUL Uncertainty)
- **Target Coverage**: 90.0%
- **Empirical Test Coverage**: 95.4%
- **Mean Interval Width**: 99.36 hours
- **Conformal Half-Width (`q_hat`)**: ±52.24 hours

## Failure Risk Classification
| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9350 |
| Precision (Macro) | 0.9342 |
| Recall (Macro) | 0.9383 |
| F1 (Macro) | 0.9355 |
| False Alarm Rate (Healthy → Warning/Critical) | 8.10% |
| False Alarm Rate (Non-Critical → Critical) | 2.20% |

## Top Global Drivers (Full Health Model)
Method: `feature_importance_sensitivity`

| Rank | Feature | Importance (%) |
| :---: | :--- | ---: |
| 1 | Cumulative Damage (Miner's) (`cumulative_damage`) | 98.78% |
| 2 | Effective Area (mm²) (`eff_area_mm2`) | 0.24% |
| 3 | Runtime (hours) (`runtime_hours`) | 0.23% |
| 4 | Thermal Resistance RθJA (°C/W) (`r_theta_ja`) | 0.16% |
| 5 | Frequency Stress Factor (`freq_stress_factor`) | 0.11% |
| 6 | Clock Frequency (GHz) (`freq_ghz`) | 0.11% |
| 7 | Ambient Temp (°C) (`ambient_temp_c`) | 0.11% |
| 8 | Rolling Junction Temp (°C) (`tj_c_roll_mean`) | 0.06% |
| 9 | Rolling Power (W) (`power_w_roll_mean`) | 0.02% |
| 10 | Current Density (A/mm²) (`current_density_a_mm2`) | 0.02% |

## Operating-Stress Driver Importance (Excludes Cumulative Damage & Runtime)

| Rank | Operating / Physics Factor | Importance (%) |
| :---: | :--- | ---: |
| 1 | Electromigration Stress Index (`em_stress_index`) | 99.04% |
| 2 | Junction Temp Tj (°C) (`tj_c`) | 0.30% |
| 3 | Thermal Ratio (Tj / Tj,max) (`thermal_stress_ratio`) | 0.28% |
| 4 | Arrhenius Thermal Factor (`arrhenius_factor`) | 0.25% |
| 5 | Workload (%) (`workload_pct`) | 0.03% |
| 6 | Workload Stress Factor (`workload_factor`) | 0.03% |
| 7 | Effective Area (mm²) (`eff_area_mm2`) | 0.03% |
| 8 | Clock Frequency (GHz) (`freq_ghz`) | 0.01% |
| 9 | Current Density (A/mm²) (`current_density_a_mm2`) | 0.01% |
| 10 | Frequency Stress Factor (`freq_stress_factor`) | 0.01% |

> *Disclaimer: Evaluated on synthetic physics-inspired telemetry. Not validated against physical semiconductor hardware failure data.*
