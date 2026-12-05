"""Data shared by the tests."""
import pytest

# Class data (orchestration guide): P = 140 - 0.05 Q, c1 = 35, c2 = 45.
A, B, C1, C2 = 140.0, 0.05, 35.0, 45.0


@pytest.fixture
def observation_dict():
    """Copy (shortened to 2 hubs) of the model.observation("VeloGrid") JSON
    printed in the Part 2 notebook, tick 15 of the shock scenario."""
    return {
        "tick": 15, "firm": "VeloGrid", "rival": "MetroMove",
        "rules": {"marginal_cost": 35.0, "rival_marginal_cost": 22.0, "fleet_cap": 1150,
                  "discount_threshold": 750, "discount_rate": 0.15, "b": 0.5,
                  "max_change": 0.2},
        "own_total_fleet": 594.43, "rival_total_fleet": 555.57, "last_total_profit": 30742.2,
        "zones": [
            {"zone": "Trindade", "a_v": 175.96, "betweenness": 0.5, "network_position": "central",
             "low_income_share": 0.048, "metro_departures": 2306, "own_fleet": 71.74,
             "rival_fleet": 70.29, "last_price": 103.51, "own_rider_share": 0.459,
             "own_riders": 146.9, "own_unserved_frac": 0.023, "last_profit": 4915.3},
            {"zone": "Cerco", "a_v": 118.0, "betweenness": 0.0, "network_position": "peripheral",
             "low_income_share": 0.409, "metro_departures": 310, "own_fleet": 30.0,
             "rival_fleet": 32.0, "last_price": 60.0, "own_rider_share": 0.5,
             "own_riders": 40.0, "own_unserved_frac": 0.0, "last_profit": 750.0},
        ],
    }
