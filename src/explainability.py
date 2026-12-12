"""Explainable AI module using SHAP TreeExplainer with automatic fallback."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config

try:
    import shap  # type: ignore

    _HAS_SHAP = True
except ImportError:
    shap = None
    _HAS_SHAP = False


class ChipExplainer:
    """Computes global and per-prediction feature attributions for ChipGuard AI.

    Uses ``shap.TreeExplainer`` when ``shap`` is installed. Otherwise falls back
    to a fast, deterministic local sensitivity × feature-importance explainer so
    the API stays identical on any Python version.
    """

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        background_stats: dict[str, dict[str, float]],
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.background_stats = background_stats
        self._shap_explainer = None

        if _HAS_SHAP:
            try:
                self._shap_explainer = shap.TreeExplainer(model)
                self.method = "shap_tree_explainer"
            except Exception:
                self._shap_explainer = None
                self.method = "feature_importance_sensitivity"
        else:
            self.method = "feature_importance_sensitivity"

    def global_importance(self, top_k: int | None = None) -> list[dict[str, Any]]:
        """Return sorted global feature importances from the trained model."""
        importances = np.asarray(self.model.feature_importances_, dtype=float)
        total = float(np.sum(importances)) or 1.0
        norm = importances / total

        items = [
            {
                "feature": feat,
                "label": config.FEATURE_DISPLAY_NAMES.get(feat, feat),
                "importance": round(float(imp), 5),
                "importance_pct": round(float(imp * 100.0), 2),
            }
            for feat, imp in zip(self.feature_names, norm)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items[:top_k] if top_k is not None else items

    def explain_instance(
        self,
        X_row: pd.DataFrame,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Explain a single prediction row (shape 1 × F).

        Negative contribution on Health Score means the feature *reduces* health
        (i.e. increases degradation risk). Positive contribution means it *supports*
        health (lower stress than baseline).
        """
        row = X_row[self.feature_names].iloc[[0]]

        if self._shap_explainer is not None:
            raw_vals = self._shap_explainer.shap_values(row)
            if isinstance(raw_vals, list):
                contrib = np.asarray(raw_vals[0], dtype=float).ravel()
            else:
                contrib = np.asarray(raw_vals, dtype=float).ravel()
        else:
            # Local baseline-replacement perturbation for exact model-aware delta
            base_pred = float(self.model.predict(row)[0])
            importances = np.asarray(self.model.feature_importances_, dtype=float)
            contrib = np.zeros(len(self.feature_names), dtype=float)

            # Perturb top-12 most important features directly through the model for speed & accuracy
            top_idx = np.argsort(importances)[::-1][:12]
            for i in top_idx:
                feat = self.feature_names[i]
                baseline_val = self.background_stats[feat]["median"]
                perturbed = row.copy()
                perturbed[feat] = baseline_val
                alt_pred = float(self.model.predict(perturbed)[0])
                # Contribution = prediction with actual value - prediction with baseline value
                contrib[i] = base_pred - alt_pred

        items: list[dict[str, Any]] = []
        for feat, val in zip(self.feature_names, contrib):
            feat_val = float(row[feat].iloc[0])
            med_val = float(self.background_stats[feat]["median"])
            direction = "increases_risk" if val < -1e-6 else ("reduces_risk" if val > 1e-6 else "neutral")
            items.append(
                {
                    "feature": feat,
                    "label": config.FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "value": round(feat_val, 4),
                    "baseline_median": round(med_val, 4),
                    "contribution": round(float(val), 4),
                    "abs_contribution": round(abs(float(val)), 4),
                    "direction": direction,
                }
            )

        items.sort(key=lambda x: x["abs_contribution"], reverse=True)
        return items[:top_k]


def compute_background_stats(df: pd.DataFrame, feature_names: list[str]) -> dict[str, dict[str, float]]:
    """Compute summary statistics used as reference baselines for explainability."""
    stats: dict[str, dict[str, float]] = {}
    for feat in feature_names:
        col = df[feat].dropna()
        stats[feat] = {
            "median": float(col.median()),
            "mean": float(col.mean()),
            "std": float(col.std()) or 1.0,
            "p10": float(col.quantile(0.10)),
            "p90": float(col.quantile(0.90)),
        }
    return stats
