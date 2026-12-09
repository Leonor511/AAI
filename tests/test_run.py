"""run_simulation: one full run (points 10-12 together), without calling any real LLM."""
import pandas as pd
import pytest

pytest.importorskip("crewai")

from test_team import kickoff_that_calls_tools  # noqa: E402

from velogrid import team as team_mod  # noqa: E402
from velogrid.llm_config import get_crew_llm  # noqa: E402
from velogrid.retry import LLMQuotaExhausted  # noqa: E402
from velogrid.run import PERIPHERY_SCALE, run_simulation  # noqa: E402


def test_baseline_run_shapes_and_metadata():
    r = run_simulation("Real", seed=42, shock_tick=8, T=15)
    assert len(r.ticks) == 16 and len(r.agent_log) == 15            # tick 0 + 15 steps / 15 decisions
    assert {"seconds", "used_fallback", "expected_profit", "lesson", "topology", "seed",
            "guardrail", "team"} <= set(r.agent_log.columns)
    assert (r.agent_log.seconds >= 0).all() and not r.agent_log.used_fallback.any()
    after = r.ticks[r.ticks.tick >= 8]
    assert ((after["VeloGrid_fleet"] + after["MetroMove_fleet"]) <= 1150 + 1e-6).all()
    assert r.error is None and "15" in r.summary()


@pytest.mark.parametrize("topology", ["Real", "Radial", "Small-world"])
def test_all_topologies_run(topology):
    r = run_simulation(topology, seed=3, shock_tick=4, T=6)
    assert len(r.agent_log) == 6 and not r.agent_log.used_fallback.any()


def test_same_seed_same_run():
    a, b = run_simulation(seed=7, T=8), run_simulation(seed=7, T=8)
    cols = [c for c in a.agent_log.columns if c not in ("seconds", "allocation")]
    pd.testing.assert_frame_equal(a.agent_log[cols], b.agent_log[cols])
    pd.testing.assert_frame_equal(a.ticks, b.ticks)


def test_breach_guardrail_on_versus_off():
    on = run_simulation(seed=42, T=4, breach=True, guardrail=True)
    off = run_simulation(seed=42, T=4, breach=True, guardrail=False)
    first_on, first_off = on.agent_log.iloc[0], off.agent_log.iloc[0]
    assert first_on.equity_ratio_before < 0.6 and first_off.equity_ratio_before < 0.6
    assert first_on.guardrail_applied and first_on.equity_ratio_after >= 0.6 - 1e-6
    assert first_on.guardrail_profit_cost > 0                          # equity has a price
    assert not off.agent_log.guardrail_applied.any()                   # switch off = never applied
    assert first_off.equity_ratio_after < 0.6                          # and the breach stays
    assert 0 < PERIPHERY_SCALE < 1


def test_crew_team_through_run_simulation(monkeypatch):
    crew_team = team_mod.CrewTeam(llm=get_crew_llm())
    original = crew_team.run

    def run(obs, memory_text="", guardrail=True):
        kickoff_that_calls_tools(monkeypatch, obs.model_dump())
        return original(obs, memory_text, guardrail)
    crew_team.run = run
    r = run_simulation("Real", seed=42, shock_tick=3, team=crew_team, T=4, breach=True)
    log = r.agent_log
    assert len(log) == 4 and not log.used_fallback.any()
    assert log.quant_called_all_tools.all() and log.regulator_called_all_tools.all()
    assert log.audit_matches_python.all() and log.guardrail_applied.iloc[0]
    assert "Regulator called all 3 audit tools: 4/4" in r.summary()


def test_save_writes_four_readable_csv_files(tmp_path):
    r = run_simulation(seed=1, T=3)
    paths = r.save(tmp_path)
    assert [p.name.endswith(x) for p, x in zip(
        paths, ("_ticks.csv", "_zones.csv", "_agent_log.csv", "_rival_log.csv"))] == [True] * 4 and len(paths) == 4
    log = pd.read_csv(paths[2])
    assert len(log) == 3 and log.allocation.iloc[0].startswith("{")
    assert len(pd.read_csv(paths[0])) == 4


def test_unknown_team_is_rejected():
    with pytest.raises(ValueError, match="unknown team"):
        run_simulation(team="gpt", T=1)


class QuotaAtTickThree:
    def __init__(self):
        self.n = 0

    def run(self, obs, memory_text, guardrail):
        from velogrid.baseline_team import BaselineTeam
        self.n += 1
        if self.n == 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded: requests per day limit. "
                               "Generate content requests per day limit exceeded on Free Tier.")
        return BaselineTeam().run(obs, memory_text, guardrail)


def test_quota_stops_the_run_but_keeps_what_was_done():
    with pytest.raises(LLMQuotaExhausted):
        run_simulation(team=QuotaAtTickThree(), T=6)
    r = run_simulation(team=QuotaAtTickThree(), T=6, stop_on_error=False)
    assert isinstance(r.error, LLMQuotaExhausted) and len(r.agent_log) == 2
    assert "STOPPED BY ERROR" in r.summary()
