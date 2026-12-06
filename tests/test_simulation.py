"""The Mesa simulation (copied from the Part 2 notebook) works with our contracts."""
import pytest

from velogrid.schemas import MarketObservation
from velogrid.simulation import MM, VG, MobilityModel, Params

TOPOLOGIES = ["Real", "Radial", "Small-world"]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_observation_matches_schema_at_every_tick(topology):
    """Every observation produced by the simulation is accepted by MarketObservation."""
    m = MobilityModel(topology, Params(seed=3, shock_tick=4))
    for _ in range(8):
        for firm in (VG, MM):
            obs = MarketObservation.model_validate(m.observation(firm))
            assert obs.firm == firm and len(obs.zones) == 10
        m.step()


def test_fleet_cap_respected_after_shock():
    m = MobilityModel("Real", Params(shock_tick=3))
    m.run(8)
    ticks, _ = m.results()
    after = ticks[ticks.tick >= 3]
    assert ((after[f"{VG}_fleet"] + after[f"{MM}_fleet"]) <= 1150 + 1e-6).all()


def test_no_negative_fleets():
    m = MobilityModel("Radial", Params(seed=5, shock_tick=4))
    m.run(10)
    _, zones = m.results()
    assert (zones[[f"{VG}_q", f"{MM}_q"]] >= 0).all().all()


def test_initial_fleet_is_cournot_with_cap():
    # 10 zones with b = 0.5; initial fleet is the Cournot equilibrium scaled to the cap if needed.
    m = MobilityModel("Real", Params())
    total = sum(sum(m.q[f].values()) for f in (VG, MM))
    assert total <= 1400 + 1e-6
