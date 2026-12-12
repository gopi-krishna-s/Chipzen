# ChipGuard AI — Member B Integration Guide (Streamlit Dashboard)

Member A (Data, Physics, ML, Explainability, Conformal Uncertainty, Recommendations) is complete and exposed through a single clean Python module: `src/chipguard_api.py`.

## Quick Start

```bash
source .venv/bin/activate
# Artifacts are already generated in data/, models/, and reports/
# To regenerate everything from scratch:
python run_pipeline.py
```

## Public API (`src/chipguard_api.py`)

Import everything you need into `app.py`:

```python
from src.chipguard_api import (
    get_chip_ids,
    get_fleet_overview,
    get_chip_history,
    predict_sample,
    simulate_what_if,
    get_feature_importance,
    get_stress_driver_importance,
    get_evaluation_metrics,
    get_input_ranges,
    get_risk_thresholds,
)
```

### 1. Overview Dashboard
```python
fleet_df = get_fleet_overview()
# Key columns:
# chip_id, regime, runtime_hours, power_w, tj_c, em_stress_index,
# health_score, pred_health_score, rul_hours, pred_rul_hours,
# pred_rul_lower, pred_rul_upper, risk_category, pred_risk_category
```

### 2. Individual Chip Analysis
```python
chip_ids = get_chip_ids()
hist_df = get_chip_history("CHIP-001")
# Plot hist_df["runtime_hours"] vs:
# - pred_health_score (and health_score)
# - pred_rul_hours with shaded band [pred_rul_lower, pred_rul_upper]
# - tj_c, power_w, em_stress_index
```

### 3. AI Explanation & Model Performance
```python
global_imp = get_feature_importance(top_k=10)
# Full health model importance (dominated by cumulative_damage — Miner's rule)

stress_drivers = get_stress_driver_importance(top_k=10)
# Operating-stress driver importance (excludes cumulative_damage & runtime):
# highlights Tj, Arrhenius, EM stress, current density, ambient temp, power, etc.

metrics = get_evaluation_metrics()
# Dict with split, health_score, rul_hours (incl. conformal),
# risk_classification (incl. false_alarm_rate_any_alert), explainability
```

### 4. Interactive What-if Simulator
```python
ranges = get_input_ranges()
# Dict keyed by: voltage_v, current_a, ambient_temp_c, freq_ghz,
# workload_pct, runtime_hours, r_theta_ja, eff_area_mm2
# Each entry: {"min", "max", "default", "step", "label"}

result = simulate_what_if(baseline_inputs, modified_inputs)
# Returns:
# {
#   "baseline": { health_score, risk_category, risk_probabilities, rul_hours,
#                 rul_interval: {lower_hours, upper_hours, confidence},
#                 physics: {power_w, tj_c, current_density_a_mm2, arrhenius_factor, em_stress_index, ...},
#                 stress_breakdown: [{factor, feature, weighted_stress, share_pct}],  # sums to 100%
#                 top_contributors: [{feature, label, value, baseline_median, contribution, direction}],
#                 recommendations: [{priority, category, action, reason}],
#                 disclaimer },
#   "modified": { ... same shape ... },
#   "deltas": { health_score_delta, rul_hours_delta, power_w_delta, tj_c_delta, em_stress_delta, risk_changed },
#   "disclaimer": "..."
# }
```

## Risk Thresholds (`get_risk_thresholds()`)
- **Healthy**: `health_score >= 70.0` (green)
- **Warning**: `40.0 <= health_score < 70.0` (amber)
- **Critical**: `health_score < 40.0` (red)

## Pre-Generated Artifacts
- `data/chip_telemetry_raw.csv` — Raw simulated telemetry (with noise, NaNs, spikes)
- `data/chip_telemetry_cleaned.csv` — Cleaned & smoothed telemetry
- `data/chip_features.csv` — Full dataset with physics-inspired stress features
- `models/` — `health_model.joblib`, `rul_model.joblib`, `risk_model.joblib`, `conformal_rul.joblib`, `model_metadata.json`
- `reports/` — `evaluation_metrics.json`, `evaluation_summary.md`, `preprocessing_report.json`

## Suggested `app.py` Pages
1. **Overview Dashboard** — KPI cards (Total Chips, Healthy/Warning/Critical counts, Avg Health), Risk distribution chart, Fleet table.
2. **Individual Chip Analysis** — Chip selector, Health & RUL degradation curve with 90% Conformal Prediction band, Physics stress charts (`Tj`, `P`, `EM stress`).
3. **AI Explanation & Evaluation** — Global feature importance bar chart, local driver waterfall for selected chip, unseen test metrics (MAE, RMSE, Precision, Recall, FAR, Conformal Coverage).
4. **What-if Simulator** — Sliders from `get_input_ranges()`, side-by-side Baseline vs Modified metrics & deltas, updated recommendations & software-simulation disclaimer.
