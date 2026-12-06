"""Point 9: HHI always between 0 and 10 000."""
import math
import random

import pytest

from velogrid.audit import hhi_by_hub
from velogrid.market import hhi


def test_hhi_known_values():
    assert hhi([100, 0]) == pytest.approx(10_000)   # monopoly
    assert hhi([50, 50]) == pytest.approx(5_000)    # symmetric duopoly
    assert hhi([25, 25, 25, 25]) == pytest.approx(2_500)
    assert math.isnan(hhi([0, 0]))                  # no fleet


@pytest.mark.parametrize("seed", range(20))
def test_hhi_between_0_and_10000(seed):
    rng = random.Random(seed)
    qs = [rng.uniform(0, 1000) for _ in range(rng.randint(1, 10))]
    assert 0 <= hhi(qs) <= 10_000


def test_duopoly_hhi_at_least_5000():
    rng = random.Random(0)
    for _ in range(100):
        assert hhi([rng.uniform(1, 1000), rng.uniform(1, 1000)]) >= 5_000 - 1e-9


def test_hhi_by_hub_alerts():
    r = hhi_by_hub({"Trindade": [90, 10], "Cerco": [50, 50], "Foz": [0, 0]})
    assert r["alert_hubs"] == ["Trindade"]
    assert r["hubs"]["Cerco"]["hhi"] == pytest.approx(5_000)
    assert r["hubs"]["Foz"]["hhi"] is None
    assert r["mean_hhi"] == pytest.approx((8_200 + 5_000) / 2)


def test_dominance_alert_threshold_is_70_percent():
    # Exactly 70% does not trigger the alert; more than 70% does (HHI 5 800 in a duopoly).
    r = hhi_by_hub({"A": [70, 30], "B": [71, 29], "C": [30, 70], "D": [57.5, 42.5]})
    assert r["alert_hubs"] == ["B"]
    assert r["hubs"]["A"]["hhi"] == pytest.approx(5_800)
    # Cournot equilibrium shares (57.5% / 42.5%) are not an alert.
    assert not r["hubs"]["D"]["alert"]
