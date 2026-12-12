# ChipGuard AI

**Intelligent, Explainable Semiconductor Health and Reliability Prediction System**  
*Predict Before Failure. Understand Before Action.*

ChipGuard AI combines physics-inspired stress equations, machine learning, explainable AI, and conformal uncertainty quantification to predict semiconductor degradation, remaining useful life (RUL), and failure risk from operating telemetry.

> **Disclaimer:** Prototype evaluated on synthetic Edge/Automotive SoC telemetry with physics-inspired degradation equations. Not validated against physical semiconductor hardware failure data.

---

## Team Split (2-Member Team)

| Member | Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Member A** | Data, Physics, ML, Explainable AI, Conformal Uncertainty, Recommendations & Backend API | `src/`, `data/`, `models/`, `reports/`, `tests/`, `run_pipeline.py`, `MEMBER_B_GUIDE.md` |
| **Member B** | Streamlit Dashboard, Plotly Visualizations, What-if Simulator UI & Integration | `app.py` (consumes `src/chipguard_api.py`) |

---

## Architecture

```text
Synthetic Telemetry (100 Edge/Automotive SoC chips, 4 regimes)
        │
        ▼
Preprocessing (invalid glitches, deduplication, interpolation, causal smoothing)
        │
        ▼
Physics-Inspired Stress Engine (P = V×I, Tj, J = I/A, Arrhenius, Black's EM, Miner's rule)
        │
        ▼
Random Forest Models (strictly disjoint 60 train / 20 calibration / 20 test chip IDs)
   ├── Health Score (0–100%)
   ├── Remaining Useful Life (hours) + Split Conformal Interval (90% target)
   └── Failure Risk (Healthy / Warning / Critical)
        │
        ▼
Explainable AI (SHAP / perturbation + 5-pillar stress breakdown + stress-driver model)
        │
        ▼
Smart Maintenance Recommendations  ──►  src/chipguard_api.py  ──►  Streamlit Dashboard (Member B)
```

---

## Evaluation Summary (20 Unseen Test Chips, 5,310 Rows)

| Metric | Value |
| :--- | ---: |
| **Health Score MAE / RMSE / R²** | `2.975` / `4.264` / `0.9775` |
| **RUL MAE / RMSE / R²** | `11.44 h` / `22.06 h` / `0.9791` |
| **Conformal RUL Coverage (90% target)** | `95.5%` (mean width `100.00 h`, `±52.62 h`) |
| **Failure Risk Accuracy** | `93.31%` |
| **Precision / Recall / F1 (Macro)** | `0.9323` / `0.9366` / `0.9336` |
| **False Alarm Rate (Non-Critical → Critical)** | `2.27%` |

See [`reports/evaluation_summary.md`](reports/evaluation_summary.md) for the full report.

---

## Quick Start

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full Member A pipeline (data → clean → physics → train → evaluate)
python run_pipeline.py

# 3. Run unit & end-to-end tests
python -m pytest -v
```

For Member B dashboard integration, see [`MEMBER_B_GUIDE.md`](MEMBER_B_GUIDE.md).
