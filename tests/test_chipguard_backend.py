"""Tests for ChipGuard AI Member A backend (data, physics, ML, XAI, API)."""

from __future__ import annotations

import numpy as np
import pytest

from src import chipguard_api, config
from src.data_generator import generate_chip_telemetry
from src.physics_features import add_physics_features, compute_instant_stress
from src.preprocessing import preprocess_telemetry
from src.train_models import split_chips_by_regime
from src.uncertainty import SplitConformalRegressor


def test_physics_equations_scalar():
    out = compute_instant_stress(
        voltage_v=1.2,
        current_a=3.0,
        ambient_temp_c=40.0,
        freq_ghz=1.8,
        workload_pct=50.0,
        r_theta_ja=10.0,
        eff_area_mm2=0.1,
    )
    assert np.isclose(out["power_w"], 3.6)
    assert np.isclose(out["tj_c"], 76.0)
    assert np.isclose(out["current_density_a_mm2"], 30.0)
    assert out["arrhenius_factor"] > 0.0
    assert out["em_stress_index"] > 0.0
    assert out["instant_damage_rate"] > 0.0


def test_data_generation_and_preprocessing_clean_all_nulls():
    raw_df = generate_chip_telemetry(num_chips=8, seed=7, max_hours=150)
    assert raw_df["chip_id"].nunique() == 8
    assert set(raw_df["regime"].unique()) == set(config.REGIMES)

    clean_df, report = preprocess_telemetry(raw_df)
    assert report["remaining_nulls"] == 0
    assert clean_df["voltage_v"].min() >= 0.5
    assert clean_df["workload_pct"].max() <= 100.0

    feat_df = add_physics_features(clean_df)
    for col in config.PHYSICS_FEATURE_COLUMNS:
        assert col in feat_df.columns
    assert not feat_df[config.MODEL_FEATURES].isna().any().any()


def test_chip_split_is_strictly_disjoint():
    raw_df = generate_chip_telemetry(num_chips=20, seed=11, max_hours=80)
    train_ids, cal_ids, test_ids = split_chips_by_regime(raw_df, seed=11)
    assert set(train_ids).isdisjoint(cal_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(cal_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(cal_ids) + len(test_ids) == 20


def test_split_conformal_regressor_coverage():
    rng = np.random.default_rng(42)
    y_cal = rng.normal(100.0, 10.0, 200)
    y_cal_pred = np.full_like(y_cal, 100.0)
    cp = SplitConformalRegressor(alpha=0.10, clip_lower=0.0)
    q_hat = cp.calibrate(y_cal, y_cal_pred)
    assert q_hat > 0

    y_test = rng.normal(100.0, 10.0, 300)
    metrics = cp.evaluate(y_test, np.full_like(y_test, 100.0))
    assert 0.82 <= metrics["empirical_coverage"] <= 0.98


def test_public_api_end_to_end():
    if not (config.MODELS_DIR / "model_metadata.json").exists():
        pytest.skip("Models not trained yet; run `python run_pipeline.py` first.")

    chip_ids = chipguard_api.get_chip_ids()
    assert len(chip_ids) == config.NUM_CHIPS

    fleet = chipguard_api.get_fleet_overview()
    assert len(fleet) == config.NUM_CHIPS
    assert {"pred_health_score", "pred_rul_hours", "pred_risk_category"}.issubset(fleet.columns)

    hist = chipguard_api.get_chip_history(chip_ids[0])
    assert len(hist) > 0
    assert (hist["pred_rul_lower"] <= hist["pred_rul_upper"]).all()

    base = {
        "voltage_v": 1.20,
        "current_a": 3.0,
        "ambient_temp_c": 45.0,
        "freq_ghz": 1.8,
        "workload_pct": 55.0,
        "runtime_hours": 150.0,
    }
    high = {
        "voltage_v": 1.45,
        "current_a": 5.2,
        "ambient_temp_c": 78.0,
        "freq_ghz": 2.4,
        "workload_pct": 92.0,
        "runtime_hours": 150.0,
    }

    sim = chipguard_api.simulate_what_if(base, high)
    assert sim["modified"]["physics"]["tj_c"] > sim["baseline"]["physics"]["tj_c"]
    assert sim["modified"]["physics"]["power_w"] > sim["baseline"]["physics"]["power_w"]
    assert len(sim["modified"]["top_contributors"]) > 0
    assert len(sim["modified"]["recommendations"]) > 0
    assert sim["modified"]["rul_interval"]["lower_hours"] <= sim["modified"]["rul_interval"]["upper_hours"]

    breakdown = sim["modified"]["stress_breakdown"]
    assert len(breakdown) == 5
    assert abs(sum(item["share_pct"] for item in breakdown) - 100.0) < 0.2

    drivers = chipguard_api.get_stress_driver_importance(top_k=10)
    assert len(drivers) > 0
    assert all(d["feature"] != "cumulative_damage" for d in drivers)

    metrics = chipguard_api.get_evaluation_metrics()
    assert metrics["rul_hours"]["conformal"]["empirical_coverage"] >= 0.88
