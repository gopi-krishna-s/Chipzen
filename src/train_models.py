"""Train Random Forest models, calibrate conformal intervals, and evaluate on unseen chips.

Uses a strictly disjoint grouped chip-ID split stratified by operating regime:
- Train: 60% of chips (36 chips, 9 per regime)
- Calibration: 20% of chips (12 chips, 3 per regime) — for Split Conformal Prediction
- Test: 20% of chips (12 chips, 3 per regime) — untouched evaluation set
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from . import config
from .explainability import ChipExplainer, compute_background_stats
from .uncertainty import SplitConformalRegressor


def split_chips_by_regime(
    df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
) -> tuple[list[str], list[str], list[str]]:
    """Split chip IDs into disjoint (train, calibration, test) sets balanced by regime."""
    rng = np.random.default_rng(seed)
    chip_meta = df[["chip_id", "regime"]].drop_duplicates().sort_values("chip_id")

    train_ids: list[str] = []
    cal_ids: list[str] = []
    test_ids: list[str] = []

    for regime in sorted(chip_meta["regime"].unique()):
        ids = chip_meta.loc[chip_meta["regime"] == regime, "chip_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * 0.20))
        n_cal = max(1, round(n * 0.20))
        test_ids.extend(ids[:n_test].tolist())
        cal_ids.extend(ids[n_test : n_test + n_cal].tolist())
        train_ids.extend(ids[n_test + n_cal :].tolist())

    return sorted(train_ids), sorted(cal_ids), sorted(test_ids)


def _compute_false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute False Alarm Rates for reliability alerting."""
    # Healthy chips mistakenly flagged as Warning or Critical
    healthy_mask = y_true == "Healthy"
    healthy_false_alarms = np.sum((y_pred != "Healthy") & healthy_mask)
    far_healthy = float(healthy_false_alarms / max(int(np.sum(healthy_mask)), 1))

    # Non-Critical chips mistakenly flagged as Critical
    non_crit_mask = y_true != "Critical"
    crit_false_alarms = np.sum((y_pred == "Critical") & non_crit_mask)
    far_critical = float(crit_false_alarms / max(int(np.sum(non_crit_mask)), 1))

    return {
        "false_alarm_rate_any_alert": round(far_healthy, 4),
        "false_alarm_rate_critical": round(far_critical, 4),
    }


def train_and_evaluate(
    features_path: Path = config.FEATURES_CSV_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Run full training, conformal calibration, evaluation, and artifact export."""
    df = pd.read_csv(features_path)
    feature_cols = list(config.MODEL_FEATURES)

    train_ids, cal_ids, test_ids = split_chips_by_regime(df, seed=seed)
    assert set(train_ids).isdisjoint(cal_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(cal_ids).isdisjoint(test_ids)

    train_df = df[df["chip_id"].isin(train_ids)].reset_index(drop=True)
    cal_df = df[df["chip_id"].isin(cal_ids)].reset_index(drop=True)
    test_df = df[df["chip_id"].isin(test_ids)].reset_index(drop=True)

    X_train, X_cal, X_test = train_df[feature_cols], cal_df[feature_cols], test_df[feature_cols]

    # 1. Health Score Regressor (0–100%)
    health_model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )
    health_model.fit(X_train, train_df["health_score"])

    # 2. Remaining Useful Life (RUL) Regressor (hours)
    rul_model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )
    rul_model.fit(X_train, train_df["rul_hours"])

    # 3. Failure Risk Classifier (Healthy / Warning / Critical)
    risk_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    risk_model.fit(X_train, train_df["risk_category"])

    # 3b. Secondary operating-stress driver model (excludes cumulative_damage / runtime)
    driver_cols = list(config.STRESS_DRIVER_FEATURES)
    stress_driver_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=11,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )
    stress_driver_model.fit(train_df[driver_cols], train_df["instant_damage_rate"])

    # 4. Split Conformal Calibration on held-out calibration chips (90% target)
    rul_cal_pred = np.clip(rul_model.predict(X_cal), 0.0, None)
    conformal = SplitConformalRegressor(alpha=config.CONFORMAL_ALPHA, clip_lower=0.0)
    conformal.calibrate(cal_df["rul_hours"].to_numpy(), rul_cal_pred)

    # 5. Evaluate strictly on unseen test chips
    health_test_pred = np.clip(health_model.predict(X_test), 0.0, 100.0)
    rul_test_pred = np.clip(rul_model.predict(X_test), 0.0, None)
    risk_test_pred = risk_model.predict(X_test)
    risk_test_true = test_df["risk_category"].to_numpy()

    coverage_metrics = conformal.evaluate(test_df["rul_hours"].to_numpy(), rul_test_pred)
    far_metrics = _compute_false_alarm_rate(risk_test_true, risk_test_pred)

    labels_order = list(config.RISK_LABELS)
    cm = confusion_matrix(risk_test_true, risk_test_pred, labels=labels_order).tolist()

    # Background stats & explainer metadata
    bg_stats = compute_background_stats(train_df, feature_cols)
    explainer = ChipExplainer(health_model, feature_cols, bg_stats)
    top_features = explainer.global_importance(top_k=10)

    driver_bg = compute_background_stats(train_df, driver_cols)
    driver_explainer = ChipExplainer(stress_driver_model, driver_cols, driver_bg)
    stress_driver_importance = driver_explainer.global_importance(top_k=10)

    metrics: dict[str, Any] = {
        "split": {
            "train_chips": train_ids,
            "calibration_chips": cal_ids,
            "test_chips": test_ids,
            "train_rows": int(len(train_df)),
            "calibration_rows": int(len(cal_df)),
            "test_rows": int(len(test_df)),
        },
        "health_score": {
            "mae": round(float(mean_absolute_error(test_df["health_score"], health_test_pred)), 3),
            "rmse": round(float(root_mean_squared_error(test_df["health_score"], health_test_pred)), 3),
            "r2": round(float(r2_score(test_df["health_score"], health_test_pred)), 4),
        },
        "rul_hours": {
            "mae": round(float(mean_absolute_error(test_df["rul_hours"], rul_test_pred)), 2),
            "rmse": round(float(root_mean_squared_error(test_df["rul_hours"], rul_test_pred)), 2),
            "r2": round(float(r2_score(test_df["rul_hours"], rul_test_pred)), 4),
            "conformal": coverage_metrics,
        },
        "risk_classification": {
            "accuracy": round(float(accuracy_score(risk_test_true, risk_test_pred)), 4),
            "precision_macro": round(float(precision_score(risk_test_true, risk_test_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(risk_test_true, risk_test_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(risk_test_true, risk_test_pred, average="macro", zero_division=0)), 4),
            "precision_weighted": round(float(precision_score(risk_test_true, risk_test_pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(risk_test_true, risk_test_pred, average="weighted", zero_division=0)), 4),
            **far_metrics,
            "labels": labels_order,
            "confusion_matrix": cm,
        },
        "explainability": {
            "method": explainer.method,
            "top_features": top_features,
            "stress_driver_importance": stress_driver_importance,
        },
    }

    # Save artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(health_model, models_dir / "health_model.joblib", compress=3)
    joblib.dump(rul_model, models_dir / "rul_model.joblib", compress=3)
    joblib.dump(risk_model, models_dir / "risk_model.joblib", compress=3)
    joblib.dump(stress_driver_model, models_dir / "stress_driver_model.joblib", compress=3)
    joblib.dump(conformal, models_dir / "conformal_rul.joblib", compress=3)

    metadata = {
        "feature_names": feature_cols,
        "stress_driver_features": driver_cols,
        "stress_driver_importance": stress_driver_importance,
        "risk_labels": list(risk_model.classes_),
        "background_stats": bg_stats,
        "explainability_method": explainer.method,
        "conformal_alpha": config.CONFORMAL_ALPHA,
        "conformal_q_hat": conformal.q_hat,
        "conformal_mode": conformal.calibration_mode,
        "split": metrics["split"],
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "evaluation_summary.md").write_text(_format_markdown_report(metrics), encoding="utf-8")

    return metrics


def _format_markdown_report(m: dict[str, Any]) -> str:
    """Render a concise Markdown evaluation report."""
    sp = m["split"]
    h = m["health_score"]
    r = m["rul_hours"]
    c = r["conformal"]
    clf = m["risk_classification"]

    lines = [
        "# ChipGuard AI — Model Evaluation Summary (Unseen Test Chips)",
        "",
        "## Dataset Split (Strictly Disjoint Chip IDs)",
        f"- **Train**: {len(sp['train_chips'])} chips ({sp['train_rows']:,} rows)",
        f"- **Calibration (Conformal)**: {len(sp['calibration_chips'])} chips ({sp['calibration_rows']:,} rows)",
        f"- **Test (Unseen)**: {len(sp['test_chips'])} chips ({sp['test_rows']:,} rows)",
        "",
        "## Regression Metrics",
        "| Target | MAE | RMSE | R² |",
        "| :--- | ---: | ---: | ---: |",
        f"| Health Score (0–100%) | {h['mae']:.3f} | {h['rmse']:.3f} | {h['r2']:.4f} |",
        f"| RUL (hours) | {r['mae']:.2f} | {r['rmse']:.2f} | {r['r2']:.4f} |",
        "",
        "## Split Conformal Prediction (RUL Uncertainty)",
        f"- **Target Coverage**: {c['target_coverage'] * 100:.1f}%",
        f"- **Empirical Test Coverage**: {c['empirical_coverage'] * 100:.1f}%",
        f"- **Mean Interval Width**: {c['mean_interval_width']:.2f} hours",
        f"- **Conformal Half-Width (`q_hat`)**: ±{c['q_hat']:.2f} hours",
        "",
        "## Failure Risk Classification",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Accuracy | {clf['accuracy']:.4f} |",
        f"| Precision (Macro) | {clf['precision_macro']:.4f} |",
        f"| Recall (Macro) | {clf['recall_macro']:.4f} |",
        f"| F1 (Macro) | {clf['f1_macro']:.4f} |",
        f"| False Alarm Rate (Healthy → Warning/Critical) | {clf['false_alarm_rate_any_alert'] * 100:.2f}% |",
        f"| False Alarm Rate (Non-Critical → Critical) | {clf['false_alarm_rate_critical'] * 100:.2f}% |",
        "",
        "## Top Global Drivers (Full Health Model)",
        f"Method: `{m['explainability']['method']}`",
        "",
        "| Rank | Feature | Importance (%) |",
        "| :---: | :--- | ---: |",
    ]
    for rank, item in enumerate(m["explainability"]["top_features"], start=1):
        lines.append(f"| {rank} | {item['label']} (`{item['feature']}`) | {item['importance_pct']:.2f}% |")

    lines.extend([
        "",
        "## Operating-Stress Driver Importance (Excludes Cumulative Damage & Runtime)",
        "",
        "| Rank | Operating / Physics Factor | Importance (%) |",
        "| :---: | :--- | ---: |",
    ])
    for rank, item in enumerate(m["explainability"]["stress_driver_importance"], start=1):
        lines.append(f"| {rank} | {item['label']} (`{item['feature']}`) | {item['importance_pct']:.2f}% |")

    lines.append("")
    lines.append(
        "> *Disclaimer: Evaluated on synthetic physics-inspired telemetry. "
        "Not validated against physical semiconductor hardware failure data.*"
    )
    return "\n".join(lines) + "\n"
