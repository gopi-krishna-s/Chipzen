"""Split Conformal Prediction for RUL uncertainty quantification."""

from __future__ import annotations

import numpy as np


class SplitConformalRegressor:
    """Distribution-free prediction interval wrapper using split conformal prediction.

    Calibrated on held-out chips (strictly disjoint chip IDs from training and test).
    Target coverage is ``1 - alpha`` (default 0.90 -> 90% interval).
    """

    def __init__(self, alpha: float = 0.10, clip_lower: float = 0.0) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.clip_lower = float(clip_lower)
        self.q_hat: float | None = None
        self.n_calibration: int = 0
        self.residual_summary: dict[str, float] = {}

    def calibrate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> float:
        """Fit the conformal quantile ``q_hat`` from calibration residuals.

        When ``groups`` (e.g. ``chip_id``) are supplied, residuals are aggregated
        per chip using each chip's ``(1 - alpha)`` quantile before computing the
        finite-sample conformal quantile across chips. This treats each chip—not
        each correlated hourly row—as the exchangeable calibration unit.
        """
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        if len(y_t) != len(y_p) or len(y_t) == 0:
            raise ValueError("y_true and y_pred must have equal, non-zero length")

        abs_err = np.abs(y_t - y_p)
        if groups is not None:
            g = np.asarray(groups)
            if len(g) != len(y_t):
                raise ValueError("groups must have the same length as y_true")
            unique_groups = np.unique(g)
            scores = np.array(
                [np.quantile(abs_err[g == uid], 1.0 - self.alpha) for uid in unique_groups],
                dtype=float,
            )
            self.calibration_mode = "chip_grouped"
        else:
            scores = abs_err
            self.calibration_mode = "row_pooled"

        n = len(scores)
        # Finite-sample conformal quantile level: ceil((n + 1) * (1 - alpha)) / n
        q_level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        self.n_calibration = n
        self.residual_summary = {
            "median_abs_err": float(np.median(abs_err)),
            "mean_abs_err": float(np.mean(abs_err)),
            "p90_abs_err": float(np.quantile(abs_err, 0.90)),
            "q_hat": self.q_hat,
            "mode": self.calibration_mode,
        }
        return self.q_hat

    def predict_interval(self, y_pred: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` prediction bounds for point predictions."""
        if self.q_hat is None:
            raise RuntimeError("SplitConformalRegressor must be calibrated before use")

        y_p = np.asarray(y_pred, dtype=float)
        lower = np.maximum(y_p - self.q_hat, self.clip_lower)
        upper = np.maximum(y_p + self.q_hat, lower)
        return lower, upper

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Compute empirical coverage and mean interval width on unseen test data."""
        y_t = np.asarray(y_true, dtype=float)
        lower, upper = self.predict_interval(y_pred)
        covered = (y_t >= lower) & (y_t <= upper)
        widths = upper - lower
        return {
            "target_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(float(np.mean(covered)), 4),
            "mean_interval_width": round(float(np.mean(widths)), 2),
            "median_interval_width": round(float(np.median(widths)), 2),
            "q_hat": round(float(self.q_hat), 2),
            "n_calibration": self.n_calibration,
            "calibration_mode": getattr(self, "calibration_mode", "row_pooled"),
        }
