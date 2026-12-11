"""Multi-run consistency (N >= 3) without a real LLM."""
import pytest

pytest.importorskip("crewai")

from test_team import kickoff_that_calls_tools  # noqa: E402

from velogrid import team as team_mod  # noqa: E402
from velogrid.baseline_team import BaselineTeam  # noqa: E402
from velogrid.consistency import FallbackError, allocation_distance, consistency  # noqa: E402
from velogrid.llm_config import get_crew_llm  # noqa: E402


def test_allocation_distance():
    assert allocation_distance({"a": 10, "b": 10}, {"a": 10, "b": 10}) == 0
    assert allocation_distance({"a": 10}, {"a": 0, "b": 10}) == pytest.approx(1.0)


def test_baseline_is_the_control_runs_are_identical():
    rep = consistency(3, 4, "baseline", seed=5)
    assert rep.summary["decision_stability"] == 1.0
    assert rep.summary["allocation_distance"] == pytest.approx(0.0, abs=1e-9)
    assert rep.summary["fallback_rate"] == 0.0 and len(rep.per_tick) == 4


def test_needs_at_least_two_runs():
    with pytest.raises(ValueError):
        consistency(1, 2, "baseline")


class NoisyTeam(BaselineTeam):
    """Stands in for an inconsistent LLM: each instance shifts its fleets differently."""
    count = 0

    def __init__(self):
        NoisyTeam.count += 1
        self.k = NoisyTeam.count

    def run(self, obs, memory_text="", guardrail=True):
        out = super().run(obs, memory_text, guardrail)
        fa = out.brief.final_allocation
        shaken = {z: v * (1 + 0.03 * self.k) for z, v in fa.allocation.items()}
        brief = out.brief.model_copy(update={
            "decision": "GO" if self.k % 2 else "CONDITIONAL GO",
            "final_allocation": fa.model_copy(update={"allocation": shaken})})
        return out.__class__(quant=out.quant, audit=out.audit, brief=brief)


def test_different_runs_lower_the_stability():
    rep = consistency(3, 3, NoisyTeam, seed=5)
    assert rep.summary["decision_stability"] < 1.0
    assert rep.summary["allocation_distance"] > 0


def test_crew_runs_report_tool_calls_and_cliff(monkeypatch, tmp_path):
    def factory():
        crew_team = team_mod.CrewTeam(llm=get_crew_llm())
        original = crew_team.run

        def run(obs, memory_text="", guardrail=True):
            kickoff_that_calls_tools(monkeypatch, obs.model_dump())
            return original(obs, memory_text, guardrail)
        crew_team.run = run
        return crew_team
    rep = consistency(3, 2, factory, seed=42, breach=True)
    s = rep.summary
    assert s["runs"] == 3 and s["ticks_compared"] == 2
    assert s["tool_call_accuracy"] == 1.0 and s["schema_compliance"] == 1.0
    assert 0.0 <= s["cliff_reported_rate"] <= 1.0
    assert len(rep.save(tmp_path, "c")) == 3


def test_each_run_is_saved_and_resume_reuses_it(tmp_path):
    calls = []

    def factory():
        calls.append(1)
        return BaselineTeam()
    first = consistency(3, 2, factory, out_dir=tmp_path, name="c", seed=5)
    assert len(calls) == 3 and len(list(tmp_path.glob("c_run*.csv"))) == 3
    (tmp_path / "c_run3.csv").unlink()                       # the PC stopped before run 3 finished
    again = consistency(3, 2, factory, out_dir=tmp_path, name="c", seed=5, resume=True)
    assert len(calls) == 4                                   # only the missing run was executed
    assert again.summary["decision_stability"] == first.summary["decision_stability"] == 1.0


class BrokenTeam(BaselineTeam):
    def run(self, obs, memory_text="", guardrail=True):
        raise RuntimeError("provider returned no content")


def test_stops_when_the_first_tick_falls_back(tmp_path):
    from velogrid.agentic_loop import AgenticFirm  # noqa: F401  (fallback is the baseline team)
    with pytest.raises(FallbackError, match="deterministic team"):
        consistency(3, 2, BrokenTeam, out_dir=tmp_path, name="b", seed=5)
    assert len(list(tmp_path.glob("b_run*.csv"))) == 1       # the finished run is kept
    ok = consistency(3, 2, BrokenTeam, seed=5, abort_on_fallback=False)
    assert ok.summary["fallback_rate"] == 1.0
