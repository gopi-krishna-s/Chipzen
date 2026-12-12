# ChipGuard AI — Model Evaluation Summary (Unseen Test Chips)

## Dataset Split (Strictly Disjoint Chip IDs)
- **Train**: 60 chips (16,939 rows)
- **Calibration (Conformal)**: 20 chips (5,503 rows)
- **Test (Unseen)**: 20 chips (5,310 rows)

## Regression Metrics
| Target | MAE | RMSE | R² |
| :--- | ---: | ---: | ---: |
| Health Score (0–100%) | 2.975 | 4.264 | 0.9775 |
| RUL (hours) | 11.44 | 22.06 | 0.9791 |

## Split Conformal Prediction (RUL Uncertainty)
- **Target Coverage**: 90.0%
- **Empirical Test Coverage**: 95.5%
- **Mean Interval Width**: 100.00 hours
- **Conformal Half-Width (`q_hat`)**: ±52.62 hours

## Failure Risk Classification
| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9331 |
| Precision (Macro) | 0.9323 |
| Recall (Macro) | 0.9366 |
| F1 (Macro) | 0.9336 |
| False Alarm Rate (Healthy → Warning/Critical) | 8.33% |
| False Alarm Rate (Non-Critical → Critical) | 2.27% |

## Top Global Drivers (Full Health Model)
Method: `feature_importance_sensitivity`

| Rank | Feature | Importance (%) |
| :---: | :--- | ---: |
| 1 | Cumulative Damage (Miner's) (`cumulative_damage`) | 98.71% |
| 2 | Effective Area (mm²) (`eff_area_mm2`) | 0.25% |
| 3 | Runtime (hours) (`runtime_hours`) | 0.24% |
| 4 | Thermal Resistance RθJA (°C/W) (`r_theta_ja`) | 0.16% |
| 5 | Clock Frequency (GHz) (`freq_ghz`) | 0.12% |
| 6 | Ambient Temp (°C) (`ambient_temp_c`) | 0.11% |
| 7 | Frequency Stress Factor (`freq_stress_factor`) | 0.11% |
| 8 | Rolling Junction Temp (°C) (`tj_c_roll_mean`) | 0.06% |
| 9 | Rolling Power (W) (`power_w_roll_mean`) | 0.03% |
| 10 | Rolling EM Stress (`em_stress_roll_mean`) | 0.03% |

## Operating-Stress Driver Importance (Excludes Cumulative Damage & Runtime)

| Rank | Operating / Physics Factor | Importance (%) |
| :---: | :--- | ---: |
| 1 | Electromigration Stress Index (`em_stress_index`) | 99.03% |
| 2 | Thermal Ratio (Tj / Tj,max) (`thermal_stress_ratio`) | 0.28% |
| 3 | Arrhenius Thermal Factor (`arrhenius_factor`) | 0.27% |
| 4 | Junction Temp Tj (°C) (`tj_c`) | 0.27% |
| 5 | Workload (%) (`workload_pct`) | 0.03% |
| 6 | Workload Stress Factor (`workload_factor`) | 0.03% |
| 7 | Effective Area (mm²) (`eff_area_mm2`) | 0.03% |
| 8 | Current Density (A/mm²) (`current_density_a_mm2`) | 0.01% |
| 9 | Frequency Stress Factor (`freq_stress_factor`) | 0.01% |
| 10 | Current Draw (A) (`current_a`) | 0.01% |

> *Disclaimer: Evaluated on synthetic physics-inspired telemetry. Not validated against physical semiconductor hardware failure data.*
