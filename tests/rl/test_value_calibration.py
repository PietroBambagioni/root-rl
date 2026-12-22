"""Calibrazione della quota di vittoria stimata dalla testa di valore (T4.5, opzione B)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "training"))
from value_calibration import calibration_report  # noqa: E402


def test_perfect_predictions_have_zero_brier_and_full_skill() -> None:
    y = np.array([1.0, 0.0, 0.0, 1.0])
    rep = calibration_report(y.copy(), y, bins=2)
    assert rep["brier"] == 0.0 and rep["skill"] == 1.0


def test_the_base_rate_has_no_skill_and_reliability_bins_count_everything() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.3).astype(float)
    rep = calibration_report(np.full(1000, y.mean()), y, bins=10)
    assert rep["skill"] == pytest.approx(0.0, abs=1e-12)
    assert sum(b["n"] for b in rep["bins"]) == 1000
    assert rep["mean_pred"] == pytest.approx(rep["mean_outcome"])


def test_overconfident_predictions_show_up_in_the_bins() -> None:
    # previsioni 0,9 su eventi che accadono metà delle volte: lo scarto lo dice il bin alto
    p = np.array([0.9] * 100 + [0.1] * 100)
    y = np.array([1.0, 0.0] * 50 + [0.0] * 100)
    rep = calibration_report(p, y, bins=10)
    top = rep["bins"][-1]
    assert top["n"] == 100 and top["mean_pred"] == pytest.approx(0.9) and top["mean_outcome"] == pytest.approx(0.5)
    assert rep["skill"] < 1.0
