"""LSTM sequence model benchmark for ChipGuard AI (PyTorch or pure-NumPy BPTT).

Predicts ``health_score`` (0-100%) and ``rul_hours`` (>= 0) purely from a
sliding window of non-cumulative telemetry & instantaneous physics features
(strictly excluding ``cumulative_damage`` and ``runtime_hours``).

Uses PyTorch when ``torch`` is installed, and automatically uses a built-in
vectorized NumPy LSTM (exact i/f/g/o gates, cell state, BPTT, Adam) otherwise.
Evaluated on the exact same strictly disjoint 60/20/20 chip-ID split as the
Random Forest models, and wrapped with ``SplitConformalRegressor`` (90% target
coverage) for an apples-to-apples benchmark.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from . import config
from .train_models import split_chips_by_regime
from .uncertainty import SplitConformalRegressor

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    _HAS_TORCH = False

# Non-cumulative sequential features: no cumulative_damage, no runtime_hours
LSTM_FEATURES = [
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "power_w",
    "tj_c",
    "current_density_a_mm2",
    "arrhenius_factor",
    "em_stress_index",
    "instant_damage_rate",
]

LSTM_SEQ_LEN = 20
LSTM_MODEL_PATH = config.MODELS_DIR / "lstm_model.joblib"
LSTM_CONFORMAL_PATH = config.MODELS_DIR / "conformal_lstm_rul.joblib"
LSTM_BENCHMARK_JSON = config.REPORTS_DIR / "lstm_benchmark.json"


def build_chip_sequences(
    df: pd.DataFrame,
    feature_cols: list[str] = LSTM_FEATURES,
    seq_len: int = LSTM_SEQ_LEN,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal sliding windows aligned 1:1 with every row of ``df``.

    Early rows (``t < seq_len - 1``) are left-padded with the chip's initial
    operating state so zero future information leaks and every chip hour
    receives a sequence prediction.
    """
    ordered = df.sort_values(["chip_id", "runtime_hours"]).reset_index(drop=True)
    X_raw = ordered[feature_cols].to_numpy(dtype=np.float32)
    if mean is None:
        mean = X_raw.mean(axis=0)
    if std is None:
        std = X_raw.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
    X_scaled = (X_raw - mean) / std

    seq_list: list[np.ndarray] = []
    y_health_list: list[np.ndarray] = []
    y_rul_list: list[np.ndarray] = []

    for _, group in ordered.groupby("chip_id", sort=False):
        idx = group.index.to_numpy()
        vals = X_scaled[idx]
        pad = np.repeat(vals[:1], seq_len - 1, axis=0)
        padded = np.concatenate([pad, vals], axis=0)
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=seq_len, axis=0)
        windows = np.transpose(windows, (0, 2, 1)).copy()
        seq_list.append(windows)
        if "health_score" in group.columns:
            y_health_list.append(group["health_score"].to_numpy(dtype=np.float32))
        if "rul_hours" in group.columns:
            y_rul_list.append(group["rul_hours"].to_numpy(dtype=np.float32))

    X_seq = np.concatenate(seq_list, axis=0)
    y_health = np.concatenate(y_health_list, axis=0) if y_health_list else np.array([], dtype=np.float32)
    y_rul = np.concatenate(y_rul_list, axis=0) if y_rul_list else np.array([], dtype=np.float32)
    return X_seq, y_health, y_rul


# ---------------------------------------------------------------------------
# Pure-NumPy BPTT LSTM (exact i/f/g/o gates + cell state + Adam)
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class NumpyLSTMRegressor:
    """Vectorized 1-layer LSTM with linear output head trained via BPTT + Adam."""

    def __init__(self, input_size: int, hidden_size: int = 32, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Xavier/Glorot init for concatenated [x_t, h_{t-1}] -> [i, f, g, o]
        scale_w = np.sqrt(2.0 / (input_size + 2 * hidden_size))
        self.W = (rng.normal(0, scale_w, (input_size + hidden_size, 4 * hidden_size))).astype(np.float32)
        self.b = np.zeros(4 * hidden_size, dtype=np.float32)
        # Positive forget-gate bias aids long-horizon sequence retention
        self.b[hidden_size : 2 * hidden_size] = 1.0

        scale_o = np.sqrt(2.0 / (hidden_size + 2))
        self.W_out = (rng.normal(0, scale_o, (hidden_size, 2))).astype(np.float32)
        self.b_out = np.zeros(2, dtype=np.float32)

    def _forward_with_cache(self, X: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]]:
        bsz, seq_len, _ = X.shape
        h_dim = self.hidden_size
        h = np.zeros((bsz, h_dim), dtype=np.float32)
        c = np.zeros((bsz, h_dim), dtype=np.float32)
        cache: list[tuple[np.ndarray, ...]] = []

        for t in range(seq_len):
            z = np.concatenate([X[:, t, :], h], axis=1)
            gates = z @ self.W + self.b
            i = _sigmoid(gates[:, :h_dim])
            f = _sigmoid(gates[:, h_dim : 2 * h_dim])
            g = np.tanh(gates[:, 2 * h_dim : 3 * h_dim])
            o = _sigmoid(gates[:, 3 * h_dim :])
            c_prev = c
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            cache.append((z, i, f, g, o, c_prev, tanh_c))

        y_hat = h @ self.W_out + self.b_out
        return y_hat, cache

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 16,
        batch_size: int = 512,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> list[float]:
        rng = np.random.default_rng(seed)
        params = [self.W, self.b, self.W_out, self.b_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        losses: list[float] = []
        n = len(X)
        d_in = self.input_size
        h_dim = self.hidden_size

        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X[idx]
                yb = y[idx]
                bsz = len(xb)

                y_hat, cache = self._forward_with_cache(xb)
                diff = y_hat - yb
                epoch_loss += float(np.mean(diff ** 2)) * bsz

                # Backpropagation Through Time (BPTT)
                dy = (2.0 / (bsz * 2)) * diff
                h_last = cache[-1][4] * cache[-1][6]
                dW_out = h_last.T @ dy
                db_out = dy.sum(axis=0)

                dh_next = dy @ self.W_out.T
                dc_next = np.zeros((bsz, h_dim), dtype=np.float32)
                dW = np.zeros_like(self.W)
                db = np.zeros_like(self.b)

                for z, i, f, g, o, c_prev, tanh_c in reversed(cache):
                    do = dh_next * tanh_c
                    do_pre = do * o * (1.0 - o)
                    dc = dh_next * o * (1.0 - tanh_c * tanh_c) + dc_next
                    df = dc * c_prev
                    df_pre = df * f * (1.0 - f)
                    di = dc * g
                    di_pre = di * i * (1.0 - i)
                    dg = dc * i
                    dg_pre = dg * (1.0 - g * g)

                    dgates = np.concatenate([di_pre, df_pre, dg_pre, do_pre], axis=1)
                    dW += z.T @ dgates
                    db += dgates.sum(axis=0)
                    dz = dgates @ self.W.T
                    dh_next = dz[:, d_in:]
                    dc_next = dc * f

                grads = [dW, db, dW_out, db_out]
                total_norm = float(np.sqrt(sum(float(np.sum(gr * gr)) for gr in grads)))
                if total_norm > 2.0:
                    scale = 2.0 / (total_norm + 1e-6)
                    grads = [gr * scale for gr in grads]

                step += 1
                lr_t = lr * np.sqrt(1.0 - beta2 ** step) / (1.0 - beta1 ** step)
                for p, gr, m_arr, v_arr in zip(params, grads, m, v):
                    m_arr[:] = beta1 * m_arr + (1.0 - beta1) * gr
                    v_arr[:] = beta2 * v_arr + (1.0 - beta2) * (gr * gr)
                    p -= lr_t * m_arr / (np.sqrt(v_arr) + eps)

            losses.append(round(epoch_loss / n, 5))
        return losses

    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        preds: list[np.ndarray] = []
        for start in range(0, len(X), batch_size):
            y_hat, _ = self._forward_with_cache(X[start : start + batch_size])
            preds.append(y_hat)
        return np.concatenate(preds, axis=0)


# ---------------------------------------------------------------------------
# Optional PyTorch LSTM (used automatically if torch is installed)
# ---------------------------------------------------------------------------
def _make_torch_model(input_size: int, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.15):
    class ChipTorchLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(nn.Linear(hidden_size, 24), nn.ReLU(), nn.Linear(24, 2))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return ChipTorchLSTM()


def train_and_evaluate_lstm(
    features_path: Path = config.FEATURES_CSV_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    epochs: int = 18,
    seq_len: int = LSTM_SEQ_LEN,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Train the LSTM sequence benchmark, calibrate Conformal RUL, and compare vs. RF."""
    np.random.seed(seed)
    t0 = time.perf_counter()

    df = pd.read_csv(features_path)
    train_ids, cal_ids, test_ids = split_chips_by_regime(df, seed=seed)

    train_df = df[df["chip_id"].isin(train_ids)].reset_index(drop=True)
    cal_df = df[df["chip_id"].isin(cal_ids)].reset_index(drop=True)
    test_df = df[df["chip_id"].isin(test_ids)].reset_index(drop=True)

    X_train_raw = train_df[LSTM_FEATURES].to_numpy(dtype=np.float32)
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    rul_scale = float(max(train_df["rul_hours"].max(), 1.0))

    X_train, y_h_tr, y_r_tr = build_chip_sequences(train_df, LSTM_FEATURES, seq_len, mean, std)
    X_cal, _, y_r_cal = build_chip_sequences(cal_df, LSTM_FEATURES, seq_len, mean, std)
    X_test, y_h_test, y_r_test = build_chip_sequences(test_df, LSTM_FEATURES, seq_len, mean, std)
    y_train_scaled = np.stack([y_h_tr / 100.0, y_r_tr / rul_scale], axis=1).astype(np.float32)

    if _HAS_TORCH:
        engine = "pytorch_lstm"
        torch.manual_seed(seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_scaled)),
            batch_size=256,
            shuffle=True,
        )
        t_model = _make_torch_model(len(LSTM_FEATURES), 48, 2, 0.15)
        opt = torch.optim.Adam(t_model.parameters(), lr=2e-3)
        crit = nn.MSELoss()
        losses: list[float] = []
        for _ in range(epochs):
            t_model.train()
            running = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(t_model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(t_model.parameters(), max_norm=2.0)
                opt.step()
                running += float(loss.item()) * len(xb)
            losses.append(round(running / len(X_train), 5))

        def _pred(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            t_model.eval()
            out_chunks = []
            with torch.no_grad():
                for s in range(0, len(x_arr), 512):
                    out_chunks.append(t_model(torch.from_numpy(x_arr[s : s + 512])).numpy())
            yb = np.concatenate(out_chunks, axis=0)
            return np.clip(yb[:, 0] * 100.0, 0.0, 100.0), np.clip(yb[:, 1] * rul_scale, 0.0, None)

        payload: dict[str, Any] = {
            "engine": engine,
            "state_dict": t_model.state_dict(),
            "hidden_size": 48,
            "num_layers": 2,
            "dropout": 0.15,
        }
    else:
        engine = "numpy_lstm"
        np_model = NumpyLSTMRegressor(input_size=len(LSTM_FEATURES), hidden_size=32, seed=seed)
        losses = np_model.fit(X_train, y_train_scaled, epochs=epochs, batch_size=512, lr=4e-3, seed=seed)

        def _pred(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            yb = np_model.predict(x_arr)
            return np.clip(yb[:, 0] * 100.0, 0.0, 100.0), np.clip(yb[:, 1] * rul_scale, 0.0, None)

        payload = {
            "engine": engine,
            "weights": {
                "W": np_model.W,
                "b": np_model.b,
                "W_out": np_model.W_out,
                "b_out": np_model.b_out,
                "input_size": np_model.input_size,
                "hidden_size": np_model.hidden_size,
            },
            "hidden_size": 32,
            "num_layers": 1,
        }

    _, r_cal_pred = _pred(X_cal)
    conformal = SplitConformalRegressor(alpha=config.CONFORMAL_ALPHA, clip_lower=0.0)
    conformal.calibrate(y_r_cal, r_cal_pred)

    h_test_pred, r_test_pred = _pred(X_test)
    conformal_metrics = conformal.evaluate(y_r_test, r_test_pred)
    elapsed = round(time.perf_counter() - t0, 2)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload.update(
        {
            "feature_names": LSTM_FEATURES,
            "seq_len": seq_len,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "rul_scale": rul_scale,
        }
    )
    joblib.dump(payload, models_dir / "lstm_model.joblib", compress=3)
    joblib.dump(conformal, models_dir / "conformal_lstm_rul.joblib", compress=3)

    lstm_size_mb = round((models_dir / "lstm_model.joblib").stat().st_size / (1024 * 1024), 3)
    rf_metrics = json.loads((reports_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    rf_size_mb = round(
        (
            (models_dir / "health_model.joblib").stat().st_size
            + (models_dir / "rul_model.joblib").stat().st_size
        )
        / (1024 * 1024),
        2,
    )

    benchmark: dict[str, Any] = {
        "lstm": {
            "engine": engine,
            "uses_cumulative_damage": False,
            "seq_len_hours": seq_len,
            "num_features": len(LSTM_FEATURES),
            "features": LSTM_FEATURES,
            "epochs": epochs,
            "train_time_sec": elapsed,
            "final_train_loss": losses[-1],
            "model_size_mb": lstm_size_mb,
            "health_score": {
                "mae": round(float(mean_absolute_error(y_h_test, h_test_pred)), 3),
                "rmse": round(float(root_mean_squared_error(y_h_test, h_test_pred)), 3),
                "r2": round(float(r2_score(y_h_test, h_test_pred)), 4),
            },
            "rul_hours": {
                "mae": round(float(mean_absolute_error(y_r_test, r_test_pred)), 2),
                "rmse": round(float(root_mean_squared_error(y_r_test, r_test_pred)), 2),
                "r2": round(float(r2_score(y_r_test, r_test_pred)), 4),
                "conformal": conformal_metrics,
            },
        },
        "random_forest": {
            "uses_cumulative_damage": True,
            "num_features": len(config.MODEL_FEATURES),
            "model_size_mb": rf_size_mb,
            "health_score": rf_metrics["health_score"],
            "rul_hours": rf_metrics["rul_hours"],
        },
        "split": {
            "train_chips": len(train_ids),
            "calibration_chips": len(cal_ids),
            "test_chips": len(test_ids),
            "test_rows": int(len(test_df)),
        },
    }
    (reports_dir / "lstm_benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    return benchmark


def is_lstm_available() -> bool:
    return LSTM_MODEL_PATH.exists() and LSTM_CONFORMAL_PATH.exists() and LSTM_BENCHMARK_JSON.exists()


def load_lstm_benchmark() -> dict[str, Any] | None:
    if not LSTM_BENCHMARK_JSON.exists():
        return None
    return json.loads(LSTM_BENCHMARK_JSON.read_text(encoding="utf-8"))


def predict_chip_lstm_history(
    chip_df: pd.DataFrame,
    model_path: Path = LSTM_MODEL_PATH,
    conformal_path: Path = LSTM_CONFORMAL_PATH,
) -> pd.DataFrame:
    """Append LSTM sequence predictions & conformal bounds to a single chip DataFrame."""
    ckpt = joblib.load(model_path)
    conformal: SplitConformalRegressor = joblib.load(conformal_path)

    ordered = chip_df.sort_values("runtime_hours").reset_index(drop=True).copy()
    X_seq, _, _ = build_chip_sequences(
        ordered,
        feature_cols=ckpt["feature_names"],
        seq_len=ckpt["seq_len"],
        mean=np.asarray(ckpt["mean"], dtype=np.float32),
        std=np.asarray(ckpt["std"], dtype=np.float32),
    )
    rul_scale = float(ckpt["rul_scale"])

    if ckpt["engine"] == "pytorch_lstm":
        if not _HAS_TORCH:
            raise RuntimeError("Saved LSTM checkpoint uses pytorch_lstm; install torch to load it.")
        t_model = _make_torch_model(
            len(ckpt["feature_names"]), ckpt["hidden_size"], ckpt["num_layers"], ckpt["dropout"]
        )
        t_model.load_state_dict(ckpt["state_dict"])
        t_model.eval()
        with torch.no_grad():
            yb = t_model(torch.from_numpy(X_seq)).numpy()
    else:
        w = ckpt["weights"]
        np_model = NumpyLSTMRegressor(input_size=w["input_size"], hidden_size=w["hidden_size"])
        np_model.W = w["W"]
        np_model.b = w["b"]
        np_model.W_out = w["W_out"]
        np_model.b_out = w["b_out"]
        yb = np_model.predict(X_seq)

    h_pred = np.clip(yb[:, 0] * 100.0, 0.0, 100.0)
    r_pred = np.clip(yb[:, 1] * rul_scale, 0.0, None)
    r_low, r_high = conformal.predict_interval(r_pred)

    ordered["lstm_health_score"] = np.round(h_pred, 2)
    ordered["lstm_rul_hours"] = np.round(r_pred, 2)
    ordered["lstm_rul_lower"] = np.round(r_low, 2)
    ordered["lstm_rul_upper"] = np.round(r_high, 2)
    return ordered


if __name__ == "__main__":
    result = train_and_evaluate_lstm()
    print(json.dumps(result, indent=2))
