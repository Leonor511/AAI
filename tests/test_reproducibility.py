"""Point 9: the simulation is reproducible with the same seed.

The Mesa simulation still lives in the Part 2 notebook (person 2). Once it is
moved to src/velogrid/simulation.py (with MobilityModel and Params), this test
runs automatically; until then it is reported as "skipped".
The same test already exists and passes inside the Part 2 notebook (section 22).
"""
import pytest

sim = pytest.importorskip("velogrid.simulation")


def run(seed):
    m = sim.MobilityModel("Real", sim.Params(seed=seed, shock_tick=5))
    m.run(10)
    return m.results()[0]


def test_same_seed_same_results():
    assert run(7).equals(run(7))


def test_different_seed_different_contagion():
    assert not run(1)["switches"].equals(run(2)["switches"])
