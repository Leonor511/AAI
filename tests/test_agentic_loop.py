"""Point 12: agentic loop, MetroMove rule, guardrail and fallback (no LLM calls)."""
import pytest

from velogrid.agentic_loop import AgenticFirm
from velogrid.baseline_team import BaselineTeam, assemble
from velogrid.memory import TickRecord, make_lesson
from velogrid.metromove_rule import AdaptiveRival
from velogrid.planning import equity_of as equity, project_allocation
from velogrid.schemas import MarketObservation
from velogrid.simulation import MM, VG, MobilityModel, Params, rule_myopic_cournot


def run_model(firm, topology="Real", seed=3, ticks=10, shock=5):
    m = MobilityModel(topology, Params(seed=seed, shock_tick=shock),
                      decide={VG: firm, MM: AdaptiveRival()})
    m.run(ticks)
    return m


@pytest.mark.parametrize("topology", ["Real", "Radial", "Small-world"])
def test_full_run_with_baseline_team(topology):
    firm = AgenticFirm(BaselineTeam())
    m = run_model(firm, topology)
    log = firm.log_frame()
    assert len(log) == 10 and not log.used_fallback.any() and log.schema_ok.all()
    ticks, _ = m.results()
    after = ticks[ticks.tick >= 5]
    assert ((after[f"{VG}_fleet"] + after[f"{MM}_fleet"]) <= 1150 + 1e-6).all()


def test_reflect_writes_lesson_from_second_tick():
    firm = AgenticFirm(BaselineTeam())
    run_model(firm)
    assert firm.log[0]["lesson"] == ""
    assert all("predicted profit" in r["lesson"] for r in firm.log[1:])
    assert firm.outputs[3].brief.lesson == firm.log[3]["lesson"]
    assert all(r.actual_profit is not None for r in firm.memory.records[:-1])


def test_memory_keeps_only_last_n():
    firm = AgenticFirm(BaselineTeam(), memory_size=3)
    run_model(firm)
    assert [r.tick for r in firm.memory.records] == [8, 9, 10]


def test_lesson_text():
    rec = TickRecord(tick=4, decision="GO", expected_profit=1000, total_fleet=500,
                     guardrail_applied=False)
    assert "accurate" in make_lesson(rec, 1050)
    assert "LOWER" in make_lesson(rec, 500)
    assert "HIGHER" in make_lesson(rec, 2000)


class BrokenTeam:
    def run(self, obs, memory_text, guardrail):
        raise ConnectionError("LLM down")


def test_fallback_when_team_fails():
    firm = AgenticFirm(BrokenTeam(), max_retries=1)
    run_model(firm, ticks=4, shock=None)
    log = firm.log_frame()
    assert log.used_fallback.all() and (log.attempts == 2).all()
    assert log.error.str.contains("ConnectionError").all()


class IgnoresGuardrailTeam:
    """Pretends to be an LLM that forgets the equity guardrail."""
    def run(self, obs, memory_text, guardrail):
        prop = {z.zone: z.own_fleet * (1.15 if z.network_position == "central" else 1.0)
                for z in obs.zones}
        return assemble(obs, prop, guardrail=False)


def test_python_enforces_guardrail_even_if_team_ignores_it(observation_dict):
    obs = MarketObservation.model_validate(observation_dict)
    out_no = AgenticFirm(IgnoresGuardrailTeam(), guardrail=False)
    out_yes = AgenticFirm(IgnoresGuardrailTeam(), guardrail=True)
    a_no, a_yes = out_no(observation_dict), out_yes(observation_dict)
    assert equity(a_no, obs)["guardrail_triggered"]            # breach without guardrail
    assert equity(a_yes, obs)["equity_ratio"] == pytest.approx(0.6, abs=1e-6)
    assert sum(a_yes.values()) == pytest.approx(sum(a_no.values()))   # same total fleet
    row = out_yes.log[0]
    assert row["guardrail_applied"] and row["guardrail_profit_cost"] >= 0
    assert out_yes.outputs[0].brief.guardrail_applied
    assert not out_no.log[0]["guardrail_applied"]


def test_allocation_respects_max_change(observation_dict):
    obs = MarketObservation.model_validate(observation_dict)
    a = AgenticFirm(BaselineTeam())(observation_dict)
    assert a == project_allocation(a, obs)


def test_adaptive_rival_with_learning_1_is_the_default_rule(observation_dict):
    rule = rule_myopic_cournot()
    mine = AdaptiveRival(learning=1.0, adaptive_gain=False, congestion_weight=0)(observation_dict)
    assert mine == pytest.approx(rule(observation_dict))


def test_adaptive_rival_remembers_past(observation_dict):
    rival = AdaptiveRival(learning=0.5)
    first = rival(observation_dict)
    observation_dict["zones"][0]["rival_fleet"] *= 2          # rival floods Trindade
    second = rival(observation_dict)
    assert second["Trindade"] < first["Trindade"]             # reacts to the rival...
    assert rival.expected["Trindade"] < observation_dict["zones"][0]["rival_fleet"]  # ...but smoothly


def test_loop_is_reproducible():
    a, b = AgenticFirm(BaselineTeam()), AgenticFirm(BaselineTeam())
    run_model(a)
    run_model(b)
    assert a.log_frame().drop(columns=["allocation"]).equals(b.log_frame().drop(columns=["allocation"]))


# --- exhausted LLM quota (Gemini free tier: 20 requests/day) ---------------------------------
from velogrid.retry import LLMQuotaExhausted, is_quota_exhausted, is_transient  # noqa: E402

DAILY = ("429 RESOURCE_EXHAUSTED. You exceeded your current quota, please check your plan and billing "
         "details. Quota exceeded for metric: generate_content_free_tier_requests, limit: 20. "
         "Generate content requests per day limit exceeded on Free Tier. Please retry in 22h10m29s.")
PER_MINUTE = "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: requests per minute. Please retry in 12s."


def test_daily_quota_is_not_transient_but_per_minute_limit_is():
    assert is_quota_exhausted(RuntimeError(DAILY)) and not is_transient(RuntimeError(DAILY))
    assert is_transient(RuntimeError(PER_MINUTE)) and not is_quota_exhausted(RuntimeError(PER_MINUTE))
    assert is_transient(RuntimeError("503 UNAVAILABLE high demand"))


class QuotaTeam:
    def run(self, obs, memory_text, guardrail):
        raise RuntimeError(DAILY)


def test_run_stops_when_quota_is_exhausted(observation_dict):
    firm = AgenticFirm(QuotaTeam())
    with pytest.raises(LLMQuotaExhausted, match="tick 15"):
        firm(observation_dict)
    assert firm.log == []                       # nothing was faked into the log


def test_quota_fallback_is_opt_in(observation_dict):
    firm = AgenticFirm(QuotaTeam(), fallback_on_quota=True)
    firm(observation_dict)
    assert firm.log[0]["used_fallback"] and "RESOURCE_EXHAUSTED" in firm.log[0]["error"]
