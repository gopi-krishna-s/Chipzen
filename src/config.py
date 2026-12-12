"""Central configuration, physical constants, and canonical schemas for ChipGuard AI."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_CSV_PATH = DATA_DIR / "chip_telemetry_raw.csv"
CLEAN_CSV_PATH = DATA_DIR / "chip_telemetry_cleaned.csv"
FEATURES_CSV_PATH = DATA_DIR / "chip_features.csv"

EVAL_METRICS_JSON = REPORTS_DIR / "evaluation_metrics.json"
EVAL_SUMMARY_MD = REPORTS_DIR / "evaluation_summary.md"

# ---------------------------------------------------------------------------
# Reproducibility & dataset scale (Edge / Automotive SoC class)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
NUM_CHIPS = 100  # 25 per operating regime (60 train / 20 calib / 20 test)
REGIMES = ("Normal", "High-Temp", "High-Stress", "Variable-Workload")

# ---------------------------------------------------------------------------
# Edge / Automotive SoC nominal physical parameters
# ---------------------------------------------------------------------------
BOLTZMANN_EV_PER_K = 8.617333262e-5  # eV / K
ACTIVATION_ENERGY_EV = 0.70          # typical silicon EM / thermal degradation
T_REF_C = 85.0                       # reference junction temp (°C)
T_REF_K = T_REF_C + 273.15
EM_CURRENT_EXPONENT = 2.0            # Black's equation exponent n

NOMINAL_VOLTAGE_V = 1.20             # core supply rail (V)
NOMINAL_CURRENT_A = 3.20             # nominal active current (A)
NOMINAL_POWER_W = NOMINAL_VOLTAGE_V * NOMINAL_CURRENT_A  # 3.84 W
NOMINAL_FREQ_GHZ = 1.80              # nominal clock frequency (GHz)
NOMINAL_AMBIENT_TEMP_C = 45.0        # typical automotive/edge enclosure (°C)
NOMINAL_R_THETA_JA = 12.5            # °C / W (junction-to-ambient)
NOMINAL_EFF_AREA_MM2 = 0.12          # effective interconnect cross-section (mm²)
NOMINAL_CURRENT_DENSITY = NOMINAL_CURRENT_A / NOMINAL_EFF_AREA_MM2
MAX_JUNCTION_TEMP_C = 125.0          # typical automotive Grade-1 Tj max (°C)

# Damage scaling tuned so Normal chips last ~400–480 hours and High-Stress ~180–280 hours
BASE_DAMAGE_PER_HOUR = 0.0022
NOMINAL_LIFE_BUDGET = 1.0            # Miner's rule failure threshold = 1.0

# ---------------------------------------------------------------------------
# Failure risk thresholds (Health Score 0–100%)
# ---------------------------------------------------------------------------
HEALTHY_THRESHOLD = 70.0   # >= 70%  -> Healthy
WARNING_THRESHOLD = 40.0   # 40–69.9 -> Warning; < 40% -> Critical
RISK_LABELS = ("Healthy", "Warning", "Critical")

# Conformal prediction target coverage for RUL interval
CONFORMAL_ALPHA = 0.10     # 1 - alpha = 90% target coverage

# ---------------------------------------------------------------------------
# Canonical column names (shared contract with Member B)
# ---------------------------------------------------------------------------
RAW_COLUMNS = [
    "chip_id",
    "regime",
    "runtime_hours",
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "r_theta_ja",
    "eff_area_mm2",
    "health_score",
    "rul_hours",
    "risk_category",
]

TELEMETRY_INPUT_COLUMNS = [
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "runtime_hours",
    "r_theta_ja",
    "eff_area_mm2",
]

PHYSICS_FEATURE_COLUMNS = [
    "power_w",
    "tj_c",
    "current_density_a_mm2",
    "arrhenius_factor",
    "em_stress_index",
    "voltage_stress_factor",
    "freq_stress_factor",
    "workload_factor",
    "thermal_stress_ratio",
    "power_density_norm",
    "instant_damage_rate",
    "cumulative_damage",
    "tj_c_roll_mean",
    "power_w_roll_mean",
    "em_stress_roll_mean",
]

MODEL_FEATURES = [
    "runtime_hours",
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "r_theta_ja",
    "eff_area_mm2",
    "power_w",
    "tj_c",
    "current_density_a_mm2",
    "arrhenius_factor",
    "em_stress_index",
    "voltage_stress_factor",
    "freq_stress_factor",
    "workload_factor",
    "thermal_stress_ratio",
    "power_density_norm",
    "instant_damage_rate",
    "cumulative_damage",
    "tj_c_roll_mean",
    "power_w_roll_mean",
    "em_stress_roll_mean",
]

# Non-cumulative features for the secondary operating-stress driver explainer
STRESS_DRIVER_FEATURES = [
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "r_theta_ja",
    "eff_area_mm2",
    "power_w",
    "tj_c",
    "current_density_a_mm2",
    "arrhenius_factor",
    "em_stress_index",
    "voltage_stress_factor",
    "freq_stress_factor",
    "workload_factor",
    "thermal_stress_ratio",
    "power_density_norm",
    "tj_c_roll_mean",
    "power_w_roll_mean",
    "em_stress_roll_mean",
]

TARGET_COLUMNS = ["health_score", "rul_hours", "risk_category"]

# Human-readable labels for Explainable AI & UI display
FEATURE_DISPLAY_NAMES = {
    "runtime_hours": "Runtime (hours)",
    "voltage_v": "Supply Voltage (V)",
    "current_a": "Current Draw (A)",
    "ambient_temp_c": "Ambient Temp (°C)",
    "freq_ghz": "Clock Frequency (GHz)",
    "workload_pct": "Workload (%)",
    "r_theta_ja": "Thermal Resistance RθJA (°C/W)",
    "eff_area_mm2": "Effective Area (mm²)",
    "power_w": "Electrical Power (W)",
    "tj_c": "Junction Temp Tj (°C)",
    "current_density_a_mm2": "Current Density (A/mm²)",
    "arrhenius_factor": "Arrhenius Thermal Factor",
    "em_stress_index": "Electromigration Stress Index",
    "voltage_stress_factor": "Voltage Stress Factor",
    "freq_stress_factor": "Frequency Stress Factor",
    "workload_factor": "Workload Stress Factor",
    "thermal_stress_ratio": "Thermal Ratio (Tj / Tj,max)",
    "power_density_norm": "Normalized Power (P / Pnom)",
    "instant_damage_rate": "Instantaneous Damage Rate",
    "cumulative_damage": "Cumulative Damage (Miner's)",
    "tj_c_roll_mean": "Rolling Junction Temp (°C)",
    "power_w_roll_mean": "Rolling Power (W)",
    "em_stress_roll_mean": "Rolling EM Stress",
}

# Valid physical bounds for preprocessing & slider metadata
INPUT_BOUNDS = {
    "voltage_v": {"min": 0.85, "max": 1.65, "default": NOMINAL_VOLTAGE_V, "step": 0.01, "label": "Supply Voltage (V)"},
    "current_a": {"min": 1.0, "max": 7.5, "default": NOMINAL_CURRENT_A, "step": 0.05, "label": "Current Draw (A)"},
    "ambient_temp_c": {"min": 15.0, "max": 95.0, "default": NOMINAL_AMBIENT_TEMP_C, "step": 1.0, "label": "Ambient Temp (°C)"},
    "freq_ghz": {"min": 0.6, "max": 3.0, "default": NOMINAL_FREQ_GHZ, "step": 0.05, "label": "Clock Frequency (GHz)"},
    "workload_pct": {"min": 10.0, "max": 100.0, "default": 60.0, "step": 1.0, "label": "Workload (%)"},
    "runtime_hours": {"min": 0.0, "max": 600.0, "default": 120.0, "step": 1.0, "label": "Runtime (hours)"},
    "r_theta_ja": {"min": 8.0, "max": 20.0, "default": NOMINAL_R_THETA_JA, "step": 0.25, "label": "Thermal Resistance RθJA (°C/W)"},
    "eff_area_mm2": {"min": 0.08, "max": 0.18, "default": NOMINAL_EFF_AREA_MM2, "step": 0.005, "label": "Effective Area (mm²)"},
}


def health_to_risk(health_score: float) -> str:
    """Map numeric health score (0–100) to Failure Risk category."""
    if health_score >= HEALTHY_THRESHOLD:
        return "Healthy"
    if health_score >= WARNING_THRESHOLD:
        return "Warning"
    return "Critical"
