"""Tests for ChipGuard AI PyTorch LSTM sequence benchmark."""

from __future__ import annotations

import pytest

from src import chipguard_api
from src.lstm_model import (
    LSTM_FEATURES,
    LSTM_SEQ_LEN,
    build_chip_sequences,
    is_lstm_available,
    load_lstm_benchmark,
    predict_chip_lstm_history,
)


def test_lstm_features_exclude_cumulative_and_runtime():
    assert "cumulative_damage" not in LSTM_FEATURES
    assert "runtime_hours" not in LSTM_FEATURES
    assert len(LSTM_FEATURES) >= 8


def test_lstm_sequence_builder_shape_and_alignment():
    chip_id = chipguard_api.get_chip_ids()[0]
    hist = chipguard_api.get_chip_history(chip_id)
    X_seq, y_h, y_r = build_chip_sequences(hist, LSTM_FEATURES, seq_len=LSTM_SEQ_LEN)
    assert X_seq.shape == (len(hist), LSTM_SEQ_LEN, len(LSTM_FEATURES))
    assert y_h.shape == (len(hist),)
    assert y_r.shape == (len(hist),)


def test_lstm_benchmark_and_inference():
    if not is_lstm_available():
        pytest.skip("LSTM model not trained yet; run `python -m src.lstm_model`.")

    bench = load_lstm_benchmark()
    assert bench is not None
    assert bench["lstm"]["uses_cumulative_damage"] is False
    assert bench["lstm"]["model_size_mb"] < 2.0
    assert bench["lstm"]["health_score"]["r2"] > 0.70

    chip_id = chipguard_api.get_chip_ids()[0]
    hist = chipguard_api.get_chip_history(chip_id)
    out = predict_chip_lstm_history(hist)
    assert {"lstm_health_score", "lstm_rul_hours", "lstm_rul_lower", "lstm_rul_upper"}.issubset(out.columns)
    assert (out["lstm_rul_lower"] <= out["lstm_rul_upper"]).all()
