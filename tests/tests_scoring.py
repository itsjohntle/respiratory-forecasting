import pytest

from respfc.evaluate.scoring import wis

FLU_LEVELS = [0.025, 0.25, 0.5, 0.75, 0.975]
FLU_VALUES = [1.5, 2.5, 3.0, 3.5, 5.0]

def test_wis_truth_inside_both_intervals():
    assert wis(FLU_LEVELS, FLU_VALUES, 3.2) == pytest.approx(0.175)

def test_wis_truth_below_50_interval():
    assert wis(FLU_LEVELS, FLU_VALUES, 2.1) == pytest.approx(0.475) # (.9 * .5 + (1 + (2/.5) * .4)*(.5/2) + 3.5*(.05/2)) / 2.5
def test_wis_truth_above_50_interval():
    assert wis(FLU_LEVELS, FLU_LEVELS, 4.0) == pytest.approx(0.535) # ((1.0 * .5) + ((1 + (2/.5) * .5)*(.5/2)) + (3.5 * (.05/2))) / 2.5

def test_wis_rsv_forecast():
    pass

def test_wis_rejects_missing_median():
    pass

def test_wis_rejects_decreasing_values():
    pass

