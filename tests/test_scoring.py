import pytest

from respfc.evaluate.scoring import wis, interval_score

LEVELS = [0.025, 0.25, 0.5, 0.75, 0.975]
FLU_VALUES = [1.5, 2.5, 3.0, 3.5, 5.0]
RSV_VALUES = [0.8, 1.4, 1.7, 2.1, 3.0]


# --- Known answers, worked by hand ---


def test_wis_truth_inside_both_intervals():
    # (0.2*0.5 + 1.0*0.25 + 3.5*0.025) / 2.5
    assert wis(LEVELS, FLU_VALUES, 3.2) == pytest.approx(0.175)


def test_wis_truth_below_50_interval():
    # (0.9*0.5 + (1 + 4*0.4)*0.25 + 3.5*0.025) / 2.5
    assert wis(LEVELS, FLU_VALUES, 2.1) == pytest.approx(0.475)


def test_wis_truth_above_50_interval():
    # (1.0*0.5 + (1 + 4*0.5)*0.25 + 3.5*0.025) / 2.5
    assert wis(LEVELS, FLU_VALUES, 4.0) == pytest.approx(0.535)


def test_wis_rsv_forecast():
    # (0.7*0.5 + (0.7 + 4*0.3)*0.25 + 2.2*0.025) / 2.5
    assert wis(LEVELS, RSV_VALUES, 2.4) == pytest.approx(0.352)


# --- Edge cases ---


def test_wis_truth_on_interval_bound_counts_as_inside():
    # y = 3.5 sits exactly on the 50% upper bound, so no penalty
    # (0.5*0.5 + 1.0*0.25 + 3.5*0.025) / 2.5
    assert wis(LEVELS, FLU_VALUES, 3.5) == pytest.approx(0.235)


def test_wis_perfect_forecast_is_zero():
    values = [3.0, 3.0, 3.0, 3.0, 3.0]
    assert wis(LEVELS, values, 3.0) == pytest.approx(0.0)


def test_wis_allows_equal_values():
    # Ties are valid: median and 0.25 quantile are both 2.5
    # (0.7*0.5 + 1.0*0.25 + 3.5*0.025) / 2.5
    values = [1.5, 2.5, 2.5, 3.5, 5.0]
    assert wis(LEVELS, values, 3.2) == pytest.approx(0.275)


# --- Bad input must raise ---


def test_wis_rejects_missing_median():
    levels = [0.025, 0.25, 0.75, 0.975]
    values = [1.5, 2.5, 3.5, 5.0]
    with pytest.raises(ValueError):
        wis(levels, values, 3.0)


def test_wis_rejects_decreasing_values():
    values = [1.5, 3.5, 3.0, 2.5, 5.0]
    with pytest.raises(ValueError):
        wis(LEVELS, values, 3.0)

def test_wis_rejects_duplicate_levels():
    levels = [0.025, 0.25, 0.5, 0.5, 0.975]
    with pytest.raises(ValueError):
        wis(levels, FLU_VALUES, 3.0)


def test_wis_rejects_mismatched_lengths():
    values = [1.5, 2.5, 3.0, 3.5]
    with pytest.raises(ValueError):
        wis(LEVELS, values, 3.0)

def test_wis_rejects_missing_upper_level():
    levels = [0.025, 0.25, 0.5, 0.75]
    values = [1.5, 2.5, 3.0, 3.5]
    with pytest.raises(ValueError):
        wis(levels, values, 3.2)

# --- Interval Score tests ---

def test_interval_score_inside_is_width():
    assert interval_score(2.5, 3.5, 3.2, 0.5) == pytest.approx(1.0)


def test_interval_score_above_adds_penalty():
    assert interval_score(2.5, 3.5, 4.0, 0.5) == pytest.approx(3.0)


def test_interval_score_below_adds_penalty():
    assert interval_score(2.5, 3.5, 2.1, 0.5) == pytest.approx(2.6)