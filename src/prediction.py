"""Inference engine for ChipGuard AI (loads saved models, XAI, conformal intervals)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config
from .explainability import ChipExplainer
from .physics_features import compute_single_feature_row, compute_stress_breakdown
from .recommendations import DISCLAIMER, generate_recommendations


class ChipGuardPredictor:
    """High-level predictor wrapping ML models, conformal uncertainty, XAI, and recommendations."""

    def __init__(
        self,
        models_dir: Path = config.MODELS_DIR,
        features_path: Path = config.FEATURES_CSV_PATH,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.features_path = Path(features_path)

        meta_path = self.models_dir / "model_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Trained model metadata not found at {meta_path}. Run `python run_pipeline.py` first."
            )

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_names: list[str] = self.metadata["feature_names"]
        self.background_stats: dict[str, dict[str, float]] = self.metadata["background_stats"]

        self.health_model = joblib.load(self.models_dir / "health_model.joblib")
        self.rul_model = joblib.load(self.models_dir / "rul_model.joblib")
        self.risk_model = joblib.load(self.models_dir / "risk_model.joblib")
        self.conformal = joblib.load(self.models_dir / "conformal_rul.joblib")
        self.risk_labels: list[str] = [str(c) for c in self.risk_model.classes_]

        self.explainer = ChipExplainer(
            model=self.health_model,
            feature_names=self.feature_names,
            background_stats=self.background_stats,
        )
        self._features_df: pd.DataFrame | None = None

    @property
    def features_df(self) -> pd.DataFrame:
        if self._features_df is None:
            self._features_df = pd.read_csv(self.features_path)
        return self._features_df

    def predict_feature_row(
        self,
        feature_dict: dict[str, float],
        top_k_explanations: int = 6,
    ) -> dict[str, Any]:
        """Run full inference on an already-computed physics feature dictionary."""
        X_row = pd.DataFrame([{f: float(feature_dict[f]) for f in self.feature_names}])

        health_pred = float(np.clip(self.health_model.predict(X_row)[0], 0.0, 100.0))
        rul_pred = float(np.clip(self.rul_model.predict(X_row)[0], 0.0, None))
        rul_low_arr, rul_high_arr = self.conformal.predict_interval(np.array([rul_pred]))
        rul_lower = float(rul_low_arr[0])
        rul_upper = float(rul_high_arr[0])

        risk_probs_raw = self.risk_model.predict_proba(X_row)[0]
        risk_probs = {
            label: round(float(prob), 4)
            for label, prob in zip(self.risk_labels, risk_probs_raw)
        }
        risk_pred = str(self.risk_model.predict(X_row)[0])

        explanations = self.explainer.explain_instance(X_row, top_k=top_k_explanations)
        stress_breakdown = compute_stress_breakdown(feature_dict)
        recommendations = generate_recommendations(
            health_score=health_pred,
            risk_category=risk_pred,
            rul_hours=rul_pred,
            rul_lower=rul_lower,
            physics=feature_dict,
            explanations=explanations,
        )

        physics_summary = {
            "power_w": round(float(feature_dict["power_w"]), 3),
            "tj_c": round(float(feature_dict["tj_c"]), 2),
            "current_density_a_mm2": round(float(feature_dict["current_density_a_mm2"]), 2),
            "arrhenius_factor": round(float(feature_dict["arrhenius_factor"]), 4),
            "em_stress_index": round(float(feature_dict["em_stress_index"]), 4),
            "voltage_stress_factor": round(float(feature_dict["voltage_stress_factor"]), 4),
            "freq_stress_factor": round(float(feature_dict["freq_stress_factor"]), 4),
            "workload_factor": round(float(feature_dict["workload_factor"]), 4),
            "thermal_stress_ratio": round(float(feature_dict["thermal_stress_ratio"]), 4),
            "instant_damage_rate": round(float(feature_dict["instant_damage_rate"]), 6),
            "cumulative_damage": round(float(feature_dict["cumulative_damage"]), 5),
        }

        return {
            "health_score": round(health_pred, 2),
            "risk_category": risk_pred,
            "risk_probabilities": risk_probs,
            "rul_hours": round(rul_pred, 1),
            "rul_interval": {
                "lower_hours": round(rul_lower, 1),
                "upper_hours": round(rul_upper, 1),
                "confidence": round(1.0 - self.conformal.alpha, 2),
            },
            "physics": physics_summary,
            "stress_breakdown": stress_breakdown,
            "explainability_method": self.explainer.method,
            "top_contributors": explanations,
            "recommendations": recommendations,
            "disclaimer": DISCLAIMER,
        }

    def predict_sample(
        self,
        inputs: dict[str, float],
        cumulative_damage_override: float | None = None,
        top_k_explanations: int = 6,
    ) -> dict[str, Any]:
        """Compute physics features from raw operating inputs and return predictions."""
        feature_dict = compute_single_feature_row(
            inputs=inputs,
            cumulative_damage_override=cumulative_damage_override,
        )
        return self.predict_feature_row(feature_dict, top_k_explanations=top_k_explanations)

    def simulate_what_if(
        self,
        baseline_inputs: dict[str, float],
        modified_inputs: dict[str, float],
    ) -> dict[str, Any]:
        """Compare baseline vs. modified operating conditions for What-if Simulator."""
        base_pred = self.predict_sample(baseline_inputs)
        mod_pred = self.predict_sample(modified_inputs)

        deltas = {
            "health_score_delta": round(mod_pred["health_score"] - base_pred["health_score"], 2),
            "rul_hours_delta": round(mod_pred["rul_hours"] - base_pred["rul_hours"], 1),
            "power_w_delta": round(mod_pred["physics"]["power_w"] - base_pred["physics"]["power_w"], 3),
            "tj_c_delta": round(mod_pred["physics"]["tj_c"] - base_pred["physics"]["tj_c"], 2),
            "em_stress_delta": round(
                mod_pred["physics"]["em_stress_index"] - base_pred["physics"]["em_stress_index"], 4
            ),
            "risk_changed": mod_pred["risk_category"] != base_pred["risk_category"],
        }

        return {
            "baseline": base_pred,
            "modified": mod_pred,
            "deltas": deltas,
            "disclaimer": (
                "What-if simulation compares modelled software predictions and is "
                "not a validated prediction of actual hardware performance."
            ),
        }

    def predict_chip_history(self, chip_id: str) -> pd.DataFrame:
        """Return full telemetry + physics + ML predictions + conformal bounds for one chip."""
        df_chip = self.features_df[self.features_df["chip_id"] == chip_id].copy()
        if df_chip.empty:
            raise KeyError(f"Unknown chip_id: {chip_id}")

        df_chip = df_chip.sort_values("runtime_hours").reset_index(drop=True)
        X = df_chip[self.feature_names]

        df_chip["pred_health_score"] = np.round(np.clip(self.health_model.predict(X), 0.0, 100.0), 2)
        rul_pred = np.clip(self.rul_model.predict(X), 0.0, None)
        rul_low, rul_high = self.conformal.predict_interval(rul_pred)
        df_chip["pred_rul_hours"] = np.round(rul_pred, 2)
        df_chip["pred_rul_lower"] = np.round(rul_low, 2)
        df_chip["pred_rul_upper"] = np.round(rul_high, 2)
        df_chip["pred_risk_category"] = self.risk_model.predict(X)
        return df_chip

    def get_fleet_overview(self) -> pd.DataFrame:
        """Return the latest operating snapshot for every chip with predictions."""
        latest_idx = self.features_df.groupby("chip_id")["runtime_hours"].idxmax()
        fleet = self.features_df.loc[latest_idx].copy().sort_values("chip_id").reset_index(drop=True)

        X = fleet[self.feature_names]
        fleet["pred_health_score"] = np.round(np.clip(self.health_model.predict(X), 0.0, 100.0), 2)
        rul_pred = np.clip(self.rul_model.predict(X), 0.0, None)
        rul_low, rul_high = self.conformal.predict_interval(rul_pred)
        fleet["pred_rul_hours"] = np.round(rul_pred, 2)
        fleet["pred_rul_lower"] = np.round(rul_low, 2)
        fleet["pred_rul_upper"] = np.round(rul_high, 2)
        fleet["pred_risk_category"] = self.risk_model.predict(X)

        cols = [
            "chip_id",
            "regime",
            "runtime_hours",
            "voltage_v",
            "current_a",
            "ambient_temp_c",
            "freq_ghz",
            "workload_pct",
            "power_w",
            "tj_c",
            "em_stress_index",
            "health_score",
            "pred_health_score",
            "rul_hours",
            "pred_rul_hours",
            "pred_rul_lower",
            "pred_rul_upper",
            "risk_category",
            "pred_risk_category",
        ]
        return fleet[[c for c in cols if c in fleet.columns]]

    def get_chip_ids(self) -> list[str]:
        return sorted(self.features_df["chip_id"].unique().tolist())

    def get_feature_importance(self, top_k: int | None = None) -> list[dict[str, Any]]:
        return self.explainer.global_importance(top_k=top_k)

    def get_stress_driver_importance(self, top_k: int | None = None) -> list[dict[str, Any]]:
        items = self.metadata.get("stress_driver_importance", [])
        return items[:top_k] if top_k is not None else items

    def get_evaluation_metrics(self) -> dict[str, Any]:
        return json.loads(config.EVAL_METRICS_JSON.read_text(encoding="utf-8"))
