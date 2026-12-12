# ChipGuard AI — Hackathon Pitch & Live Demo Guide

**Tagline:** *Predict Before Failure. Understand Before Action. Self-Heal Before Downtime.*

---

## 1. Pre-Demo Checklist (2 Minutes Before Presenting)

```bash
cd /home/gopi/Documents/chipzen/Chipzen
# Confirm all 13 automated tests pass
.venv/bin/python -m pytest -v

# Start the live 5-page dashboard (if not already running at http://127.0.0.1:8501)
.venv/bin/streamlit run app.py --server.headless true --server.port 8501 --server.address 127.0.0.1
```

Keep **one terminal** open with `.venv/bin/python demo_cli.py` ready as an instant backup.

---

## 2. Three-Minute Pitch Script (2-Member Team)

### 0:00 – 0:40 | Problem & Solution *(Member A)*
> "Critical systems—automotive ECUs, satellites, medical devices, industrial controllers—depend on semiconductor chips operating under high heat, voltage swings, and burst workloads. Traditional monitoring only reacts *after* a static threshold breaks.
>
> **ChipGuard AI** combines **physics-inspired stress equations** with **machine learning, conformal uncertainty, explainable AI, and closed-loop auto-remediation** to predict degradation *before* failure, explain *why*, quantify *uncertainty*, and automatically *correct* operating conditions."

### 0:40 – 1:40 | Physics + ML + Conformal + XAI *(Member A)*
> "We simulated **100 Edge/Automotive SoC chips (27,752 hourly rows)** across Normal, High-Temp, High-Stress, and Variable-Workload regimes, injected realistic glitches and missingness, and cleaned them cleanly.
>
> Our physics engine calculates power ($P = V \times I$), junction temperature ($T_j$), current density ($J = I/A$), Arrhenius thermal acceleration, Black's electromigration stress, and Miner's cumulative damage.
>
> Crucially, we evaluate strictly on **20 unseen test chip IDs**—no data leakage across hours of the same chip:
> - **Health Score:** R² `0.9776` (MAE `2.97`)
> - **Remaining Useful Life (RUL):** R² `0.9781` (MAE `11.82 h`)
> - **90% Split Conformal Interval:** **`95.4%` empirical coverage** on unseen chips
> - **Failure Risk Accuracy:** **`93.50%`** (`Healthy`, `Warning`, `Critical`)"

### 1:40 – 3:00 | Live Dashboard & Self-Healing Demo *(Member B)*
Walk live through the 5 pages at `http://127.0.0.1:8501`:

1. **Overview Dashboard** *(10s)*
   - Show the 100-chip KPIs (`Total Chips: 100`, `Warning: 11`, `Critical: 89`) and the `Tj vs. Predicted Health Score` scatter plot.
2. **Individual Chip Analysis** *(20s)*
   - Select `CHIP-001`.
   - Point out the **90% Conformal Prediction shaded band** around RUL—we never pretend an RUL estimate is exact.
   - Toggle **`Overlay LSTM sequence model (no cumulative_damage)`** to show the sequence-only deep learning comparison.
3. **AI Explanation & Evaluation** *(15s)*
   - Scroll to the **Random Forest vs. LSTM (20h window)** benchmark table and the **Operating-Stress Drivers** chart (which strips out `cumulative_damage` so engineers see `Electromigration`, `Tj`, and `Arrhenius` clearly).
4. **What-if Simulator** *(15s)*
   - Show the live **Healthy → Critical** shift (`81.9% → 0.0%`), the **5-pillar stress breakdown donut chart**, and the **`🛠️ Auto-Find Solution & Correct This Stress State`** expander (`Tj` drops `-92.8°C`, damage rate cut `99.5%`).
5. **Auto-Remediation & Self-Healing** *(20s — Finale!)*
   - Open **Single-Chip Inspector** on `CHIP-001` around mid-life Warning state (e.g., `~356 h`, `41.5%` health) and click **`🛠️ Auto-Diagnose & Apply Correction for This Chip`**:
     - Diagnoses `Thermal over-temperature (Tj = 90.4°C)`
     - Applies **DVFS Voltage Scale (`1.23 V → 1.05 V`)** + **Active Cooling (`45.9°C → 42.0°C`)**
     - Cuts damage rate by **`54.3%` (`2.2×` life extension, `+214 h` projected RUL)** and logs the audit record!
   - Briefly show **Fleet Auto-Heal** (`100` scanned, `79.9%` avg damage rate cut) and **Remediation Audit Log**.

---

## 3. Judge Q&A Cheat-Sheet

| Likely Judge Question | Crisp, Honest Answer |
| :--- | :--- |
| **"Is this trained on real fab/field failure data?"** | "No—public semiconductor run-to-failure datasets are scarce, so we built a synthetic Edge/Automotive SoC generator driven by real reliability equations (Arrhenius, Black's EM, Miner's rule) plus sensor noise and glitches. Every prediction includes a software-simulation disclaimer." |
| **"Why did you test on separate Chip IDs?"** | "Splitting rows randomly leaks future/adjacent hours of the same chip. We used a strictly disjoint **60 train / 20 conformal calibration / 20 unseen test** chip split so all reported metrics measure generalization to new chips." |
| **"Why is `cumulative_damage` 98.7% of feature importance?"** | "Because Miner's cumulative damage is the true degradation accumulator! To avoid hiding actionable signals, we built a **3-view XAI stack**: (1) full-model importance, (2) a secondary operating-stress driver model excluding `cumulative_damage`, and (3) an exact 5-pillar physics stress breakdown." |
| **"How does Conformal Prediction work here?"** | "We calibrate residual quantiles on 20 held-out calibration chips (`alpha = 0.10`, 90% target) and get **`95.4%` empirical coverage** on the 20 unseen test chips with a mean interval width of `99.36 h`." |
| **"Why compare Random Forest vs. LSTM?"** | "To prove the trade-off transparently: Random Forest with cumulative features gets R² `0.978`, while a sequence-only 20h LSTM (without `cumulative_damage`) gets R² `0.790` on Health. Random Forest also runs sub-millisecond for live What-if sliders." |
| **"Can software really 'fix' a failing chip?"** | "Software cannot undo physical silicon wear that has already occurred. So when health is `<15%`, our engine honestly triggers **`failover_required`** (limp-mode + hot-swap replacement). For recoverable Warning/stress states, DVFS + workload + cooling cuts *future* damage rate (`54%–99%`) to extend remaining life." |
| **"What happens if internet/Firebase goes down during the demo?"** | "Our structured backend (`src/backend/repository.py`) uses Cloud Firestore with least-privilege `firestore.rules` when credentials are set, and seamlessly falls back to `local_fallback` JSON storage (`data/store/`) offline—zero demo risk." |
