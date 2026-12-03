import numpy as np
import pytest

from src.models.rules import TemporalRules, yaw_degrees


def _yaw_matrix(degrees):
    theta = np.deg2rad(degrees)
    matrix = np.eye(4)
    matrix[0, 0] = matrix[2, 2] = np.cos(theta)
    matrix[0, 2] = np.sin(theta)
    matrix[2, 0] = -np.sin(theta)
    return matrix


def test_yaw_degrees_known_rotation():
    assert yaw_degrees(_yaw_matrix(40)) == pytest.approx(40)
    assert yaw_degrees(_yaw_matrix(-25)) == pytest.approx(-25)
    assert yaw_degrees(np.eye(4)) == pytest.approx(0)


def test_yaw_degrees_rejects_bad_matrix():
    with pytest.raises(ValueError):
        yaw_degrees(np.zeros((3, 3)))
    bad = np.eye(4)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        yaw_degrees(bad)


def test_head_turned_needs_persistence():
    rules = TemporalRules()
    states = [rules.update(i * 0.1, 0.3, 0.1, 0, yaw=45)["state"] for i in range(15)]
    assert states[5] == 0  # 0.5 s turned: not yet
    assert states[12] == 4  # 1.2 s turned: head turned


def test_small_yaw_is_not_head_turned():
    rules = TemporalRules()
    states = [rules.update(i * 0.1, 0.3, 0.1, 0, yaw=10)["state"] for i in range(30)]
    assert set(states) == {0}


def test_yaw_is_optional_and_old_calls_unchanged():
    rules = TemporalRules()
    assert rules.update(0, 0.3, 0.1, 0)["state"] == 0
    assert rules.update(0.1)["state"] is None


def test_eyes_closed_takes_priority_over_head_turned():
    rules = TemporalRules()
    states = [rules.update(i * 0.1, 0.1, 0.1, 0, yaw=45)["state"] for i in range(15)]
    assert states[12] == 1
