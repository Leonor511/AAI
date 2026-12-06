"""Point 9: the simulation is reproducible with the same seed.

The Mesa model lives in src/velogrid/simulation.py (copied from the Part 2
notebook, person 2). The same seed must give exactly the same results.
"""


from velogrid import simulation as sim


def run(seed):
    m = sim.MobilityModel("Real", sim.Params(seed=seed, shock_tick=5))
    m.run(10)
    return m.results()[0]


def test_same_seed_same_results():
    assert run(7).equals(run(7))


def test_different_seed_different_contagion():
    assert not run(1)["switches"].equals(run(2)["switches"])
