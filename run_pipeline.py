"""One-command pipeline runner for ChipGuard AI (Member A Backend).

Stages:
1. Generate synthetic Edge/Automotive SoC telemetry (60 chips, 4 regimes).
2. Preprocess & clean raw telemetry (invalid values, NaNs, noise smoothing).
3. Compute physics-inspired stress & cumulative damage features.
4. Train Random Forest models (Health, RUL, Risk), calibrate Split Conformal
   intervals, and evaluate strictly on unseen test chip IDs.
"""

from __future__ import annotations

import json
import time

from src import config
from src.data_generator import save_raw_dataset
from src.physics_features import add_physics_features
from src.preprocessing import clean_and_save
from src.train_models import train_and_evaluate


def main() -> None:
    t0 = time.perf_counter()

    print("[1/4] Generating synthetic semiconductor telemetry...")
    raw_df = save_raw_dataset(config.RAW_CSV_PATH)
    print(f"      -> {len(raw_df):,} rows, {raw_df['chip_id'].nunique()} chips saved to {config.RAW_CSV_PATH.name}")

    print("[2/4] Preprocessing and cleaning telemetry...")
    clean_df, prep_report = clean_and_save(config.RAW_CSV_PATH, config.CLEAN_CSV_PATH)
    print(
        f"      -> {prep_report['rows_out']:,} rows cleaned "
        f"(invalid fixed: {prep_report['total_invalid_replaced']}, "
        f"missing imputed: {prep_report['total_missing_imputed']}, "
        f"remaining nulls: {prep_report['remaining_nulls']})"
    )

    print("[3/4] Computing physics-inspired stress & cumulative damage features...")
    feat_df = add_physics_features(clean_df, rolling_window=10, compute_cumulative=True)
    config.FEATURES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(config.FEATURES_CSV_PATH, index=False)
    print(f"      -> {len(feat_df.columns)} columns saved to {config.FEATURES_CSV_PATH.name}")

    print("[4/4] Training Random Forest models, calibrating Conformal RUL, and evaluating...")
    metrics = train_and_evaluate(config.FEATURES_CSV_PATH, config.MODELS_DIR, config.REPORTS_DIR)

    # Save preprocessing summary alongside evaluation report
    (config.REPORTS_DIR / "preprocessing_report.json").write_text(
        json.dumps(prep_report, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    h = metrics["health_score"]
    r = metrics["rul_hours"]
    c = r["conformal"]
    clf = metrics["risk_classification"]

    print("\n=== ChipGuard AI Evaluation (Unseen Test Chips) ===")
    print(f"Health Score   -> MAE: {h['mae']:.3f}, RMSE: {h['rmse']:.3f}, R²: {h['r2']:.4f}")
    print(f"RUL (hours)    -> MAE: {r['mae']:.2f}, RMSE: {r['rmse']:.2f}, R²: {r['r2']:.4f}")
    print(
        f"Conformal RUL  -> Coverage: {c['empirical_coverage']*100:.1f}% "
        f"(target {c['target_coverage']*100:.0f}%), Mean Width: {c['mean_interval_width']:.2f} h"
    )
    print(
        f"Risk Classif.  -> Accuracy: {clf['accuracy']:.4f}, "
        f"Precision(M): {clf['precision_macro']:.4f}, Recall(M): {clf['recall_macro']:.4f}, "
        f"FAR(Healthy->Alert): {clf['false_alarm_rate_any_alert']*100:.2f}%"
    )
    print(f"Explainability -> {metrics['explainability']['method']}")
    print(f"\nDone in {elapsed:.1f}s. Artifacts saved in data/, models/, reports/.")


if __name__ == "__main__":
    main()
