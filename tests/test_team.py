"""Point 10: VeloGrid's team (team.py) without calling any LLM.

Crew.kickoff is replaced by a fake that returns typed outputs, so we test everything around the
LLM: agents, tools, contracts, memory in the prompts, the guardrail switch, the Python checks and
the connection with the agentic loop. The behaviour of a real LLM is tested by running
`uv run python -m velogrid.team`.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("crewai")

from velogrid import team  # noqa: E402
from velogrid.agentic_loop import AgenticFirm  # noqa: E402
from velogrid.baseline_team import assemble  # noqa: E402
from velogrid.metromove_rule import AdaptiveRival  # noqa: E402
from velogrid.schemas import MarketObservation  # noqa: E402
from velogrid.simulation import MM, VG, MobilityModel, Params  # noqa: E402
from velogrid.whatif import equity, simulate  # noqa: E402


class FakeLLM:  # run_team only passes it to Agent
    pass


@pytest.fixture
def real_llm():
    from velogrid.llm_config import get_crew_llm
    return get_crew_llm()


def central_greedy(obs):
    return {z["zone"]: z["own_fleet"] * (1.2 if z["network_position"] == "central" else 0.8)
            for z in obs["zones"]}


def fake_kickoff(monkeypatch, obs, proposal=None, spy=None, broken=False):
    """The 'LLM' proposes `proposal`, audits it and ignores the guardrail."""
    def kickoff(self):
        if spy is not None:
            spy["tasks"] = list(self.tasks)
        out = assemble(MarketObservation.model_validate(obs),
                       proposal or central_greedy(obs), guardrail=False)
        pyd = [out.quant, out.audit, out.brief]
        if broken:
            pyd[1] = None                       # the Regulator broke its Pydantic contract
        return SimpleNamespace(tasks_output=[SimpleNamespace(pydantic=p) for p in pyd])
    monkeypatch.setattr(team.Crew, "kickoff", kickoff)


@pytest.fixture
def obs():
    m = MobilityModel("Real", Params(seed=42, shock_tick=3))
    for _ in range(4):
        m.step()
    return m.observation(VG)


def test_crew_is_built_with_contracts_tools_and_context(monkeypatch, obs, real_llm):
    spy = {}
    fake_kickoff(monkeypatch, obs, spy=spy)
    team.run_team(obs, llm=real_llm, verbose=False)
    plan, check, final = spy["tasks"]
    assert [t.output_pydantic.__name__ for t in spy["tasks"]] == [
        "FleetAllocation", "RegulatoryAudit", "ExecutiveBrief"]
    assert [t.name for t in plan.agent.tools] == ["cournot_network_solver", "evaluate_allocation"]
    assert {"hhi_by_hub", "predatory_pricing_detector", "sdg_equity_ratio"} <= {
        t.name for t in check.agent.tools}
    assert check.context == [plan] and final.context == [plan, check]


@pytest.fixture
def breach_obs(obs):
    """Peripheral hubs start with 55% of their fleet: the equity ratio is well below 0.6."""
    for z in obs["zones"]:
        if z["network_position"] == "peripheral":
            z["own_fleet"] *= 0.55
    return obs


def greedy_centre(obs):
    return {z["zone"]: z["own_fleet"] * (1.2 if z["network_position"] == "central" else 1.0)
            for z in obs["zones"]}


def test_python_forces_guardrail_when_team_ignores_it(monkeypatch, breach_obs, real_llm):
    fake_kickoff(monkeypatch, breach_obs, proposal=greedy_centre(breach_obs))
    out = team.run_team(breach_obs, llm=real_llm, verbose=False)
    b = out["brief"]
    assert out["forced_by_python"] and b.guardrail_applied and b.guardrail_profit_cost >= 0
    assert b.equity_ratio_after >= 0.6 - 1e-6
    assert out["audit"].guardrail_triggered and out["audit_matches_python"]


def test_guardrail_switch_off(monkeypatch, breach_obs, real_llm):
    fake_kickoff(monkeypatch, breach_obs, proposal=greedy_centre(breach_obs))
    out = team.run_team(breach_obs, llm=real_llm, verbose=False, guardrail=False)
    b = out["brief"]
    assert not out["forced_by_python"] and not b.guardrail_applied and b.guardrail_profit_cost == 0
    fleet = simulate(breach_obs, b.final_allocation.allocation)["fleet"]
    assert equity(breach_obs, fleet)["guardrail_triggered"]     # the breach is left in place
    assert b.equity_ratio_after < 0.6


def test_memory_and_off_switch_reach_the_prompts(monkeypatch, obs, real_llm):
    spy = {}
    fake_kickoff(monkeypatch, obs, spy=spy)
    team.run_team(obs, llm=real_llm, verbose=False, guardrail=False, memory="LESSON-XYZ")
    plan, _, final = spy["tasks"]
    assert "LESSON-XYZ" in plan.description and "LESSON-XYZ" in final.description
    assert "switched OFF" in final.description
    team.run_team(obs, llm=real_llm, verbose=False, guardrail=True)
    assert "MUST move vehicles" in spy["tasks"][2].description


def test_broken_contract_raises(monkeypatch, obs, real_llm):
    fake_kickoff(monkeypatch, obs, broken=True)
    with pytest.raises(ValueError, match="Pydantic contract"):
        team.run_team(obs, llm=real_llm, verbose=False)


def test_agentic_loop_survives_a_broken_agent(monkeypatch, real_llm):
    """Full simulation: the Regulator breaks its contract at tick 3 -> fallback, run goes on."""
    calls = {"n": 0}

    def kickoff(self):
        calls["n"] += 1
        obs = MarketObservation.model_validate(state["obs"])
        out = assemble(obs, central_greedy(state["obs"]), guardrail=False)
        broken = obs.tick == 3
        return SimpleNamespace(tasks_output=[SimpleNamespace(pydantic=p) for p in
                                             (out.quant, None if broken else out.audit, out.brief)])
    state = {}
    monkeypatch.setattr(team.Crew, "kickoff", kickoff)

    crew_team = team.CrewTeam(llm=real_llm)
    original = crew_team.run

    def run(obs, memory_text="", guardrail=True):
        state["obs"] = obs.model_dump()
        return original(obs, memory_text, guardrail)
    crew_team.run = run

    firm = AgenticFirm(crew_team, max_retries=1)
    m = MobilityModel("Real", Params(seed=42, shock_tick=6), decide={VG: firm, MM: AdaptiveRival()})
    m.run(8)
    log = firm.log_frame()
    assert len(log) == 8
    assert log.used_fallback.tolist() == [t == 3 for t in log.tick]
    assert log.loc[log.tick == 3, "error"].iloc[0].startswith("ValueError")
    assert log.loc[log.tick != 3, "audit_matches_python"].all()
    assert log.guardrail_applied.any()
    assert firm.memory.records[-1].tick == 8


# --- transient LLM errors (503 "high demand") --------------------------------
from velogrid.retry import is_transient, retry_transient  # noqa: E402


def test_is_transient():
    assert is_transient(RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand"))
    assert is_transient(TimeoutError("request timed out"))
    assert not is_transient(ValueError("an agent did not respect its Pydantic contract"))
    assert not is_transient(ValueError("input_value=429.5 is not valid"))     # a number is not an HTTP code


def test_retry_transient_waits_and_gives_up():
    waits, calls = [], {"n": 0}

    def flaky():
        calls["n"] += 1
        raise RuntimeError("503 UNAVAILABLE high demand")
    with pytest.raises(RuntimeError):
        retry_transient(flaky, attempts=4, wait=5, sleep=waits.append)
    assert calls["n"] == 4 and waits == [5, 10, 20]               # growing wait, no sleep after the last try


def test_contract_errors_are_not_waited_for():
    waits, calls = [], {"n": 0}

    def broken():
        calls["n"] += 1
        raise ValueError("an agent did not respect its Pydantic contract")
    with pytest.raises(ValueError):
        retry_transient(broken, sleep=waits.append)
    assert calls["n"] == 1 and waits == []


def test_crewteam_recovers_from_503(monkeypatch, obs, real_llm):
    fake_kickoff(monkeypatch, obs)
    real = team.run_team
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand")
        return real(*a, **k)
    monkeypatch.setattr(team, "run_team", flaky)
    waits = []
    out = team.CrewTeam(llm=real_llm, wait=3, sleep=waits.append).run(MarketObservation.model_validate(obs))
    assert calls["n"] == 3 and waits == [3, 6]
    assert out.brief.final_allocation.allocation


# --- real tool calls are recorded; a hallucinating Regulator is caught and repaired ----------
from velogrid import whatif  # noqa: E402
from velogrid.baseline_team import build_audit  # noqa: E402
from velogrid.schemas import RegulatoryAudit, SDGAssessment  # noqa: E402

ALL_AUDIT_TOOLS = ("build_audit_inputs", "hhi_by_hub", "predatory_pricing_detector", "sdg_equity_ratio")


def kickoff_that_calls_tools(monkeypatch, obs, regulator_tools=ALL_AUDIT_TOOLS, hallucinate=False,
                             proposal=None, omit_cliff_note=False, partner_summary=None):
    """Fake crew that CALLS the (recorded) tools like an LLM would. With hallucinate=True it
    reproduces the log of the local model: only some audit tools are called, the report
    invents equity_ratio=0.8 and flags every hub, and the Partner repeats the 0.8, claims
    a tool it did not call and writes a lesson at tick 0."""
    def kickoff(self):
        plan, check, final = self.tasks
        om = MarketObservation.model_validate(obs)
        out = assemble(om, proposal or central_greedy(obs), guardrail=False)
        alloc = out.quant.allocation
        q = {t.name: t for t in plan.agent.tools}
        q["cournot_network_solver"].run(a_by_hub={z["zone"]: z["a_v"] for z in obs["zones"]},
                                        b=0.5, c1=35.0, c2=obs["rules"]["rival_marginal_cost"],
                                        fleet_cap=obs["rules"]["fleet_cap"])
        q["evaluate_allocation"].run(allocation=alloc)
        r = {t.name: t for t in check.agent.tools}
        ai = whatif.audit_inputs(obs, alloc)
        for name in regulator_tools:
            args = {"allocation": alloc} if name == "build_audit_inputs" else ai[name]
            r[name].run(**args)
        audit_out, brief = out.audit, out.brief
        if partner_summary:        # what the Partner writes ({before} = the true ratio of the proposal)
            brief = brief.model_copy(update={"summary": partner_summary.format(before=audit_out.equity_ratio)})
        if omit_cliff_note:        # right numbers, but the Regulator forgot the 750-vehicle note
            audit_out = audit_out.model_copy(update={"notes": ""})
        if hallucinate:
            # a coherent but WRONG report (the schema validators reject an incoherent one)
            audit_out = RegulatoryAudit(**{**audit_out.model_dump(), "equity_ratio": 0.8,
                                           "guardrail_triggered": False,
                                           "vehicles_to_move_to_periphery": 0.0,
                                           "compliant": not audit_out.predatory_flags,
                                           "high_concentration_hubs": [z["zone"] for z in obs["zones"]]})
            brief = brief.model_copy(update={
                "sdgs": [SDGAssessment(sdg=10, name="Reduced Inequalities", metric_value=0.8,
                                       justification="The calculated equity ratio (0.8) is above 0.6."),
                         SDGAssessment(sdg=11, name="Sustainable Cities",
                                       justification="Sustainable urban mobility for all hubs.")],
                "key_risks": ["High concentration in all hubs (HHI alerts)"],
                "lesson": "Invented lesson at tick 0.",
                "final_allocation": brief.final_allocation.model_copy(
                    update={"tools_used": ["sdg_equity_ratio"]})})
        return SimpleNamespace(tasks_output=[SimpleNamespace(pydantic=p)
                                             for p in (out.quant, audit_out, brief)])
    monkeypatch.setattr(team.Crew, "kickoff", kickoff)


def test_recorded_tool_counts_calls_and_keeps_the_original():
    from velogrid import tools
    log = []
    wrapped = team.recorded(tools.sdg_equity_ratio, log)
    wrapped.run(fleet={"A": 100, "B": 20}, demand={"A": 150, "B": 120},
                position={"A": "central", "B": "peripheral"})
    assert log == ["sdg_equity_ratio"] and wrapped.name == "sdg_equity_ratio"
    tools.sdg_equity_ratio.run(fleet={"A": 1, "B": 1}, demand={"A": 1, "B": 1},
                               position={"A": "central", "B": "peripheral"})
    assert log == ["sdg_equity_ratio"]                        # the original does not record


def test_honest_team_is_not_repaired_and_tools_used_is_truthful(monkeypatch, obs, real_llm):
    kickoff_that_calls_tools(monkeypatch, obs)
    out = team.run_team(obs, llm=real_llm, verbose=False)
    assert out["audit_matches_python"] and not out["regulator_repaired"] and not out["narrative_corrected"]
    assert out["quant_called_all_tools"] and out["regulator_called_all_tools"]
    assert out["proposal"].tools_used == ["cournot_network_solver", "evaluate_allocation"]
    assert out["tools_called"]["regulator"] == list(ALL_AUDIT_TOOLS)


def test_hallucinating_regulator_is_detected_and_repaired(monkeypatch, obs, real_llm):
    """What the local model did in the real run: skipped 2 of the 3 audit tools and made up 0.8."""
    kickoff_that_calls_tools(monkeypatch, obs, regulator_tools=("build_audit_inputs", "hhi_by_hub"),
                             hallucinate=True)
    out = team.run_team(obs, llm=real_llm, verbose=False)
    truth = build_audit(MarketObservation.model_validate(obs), out["proposal"].allocation)

    assert not out["audit_matches_python"] and out["regulator_repaired"]       # failure is MEASURED...
    assert set(out["audit_differences"]) == {"equity_ratio", "high_concentration_hubs"}
    assert not out["regulator_called_all_tools"] and out["quant_called_all_tools"]
    assert out["tools_called"]["regulator"] == ["build_audit_inputs", "hhi_by_hub"]

    assert out["audit"].equity_ratio == pytest.approx(truth.equity_ratio)      # ...and CORRECTED
    assert out["audit"].high_concentration_hubs == []
    b = out["brief"]
    assert out["audit"].equity_ratio == pytest.approx(b.equity_ratio_after, abs=1e-3)
    assert b.sdgs[0].metric_value == b.equity_ratio_after != 0.8
    assert "Python check" in b.summary and "all hubs" not in " ".join(b.key_risks)
    assert out["narrative_corrected"]
    assert b.lesson == ""                                       # the LLM never writes the lesson
    assert b.final_allocation.tools_used == []                  # the Partner called no tool


def test_loop_log_shows_the_regulator_failures(monkeypatch, real_llm):
    state = {}
    crew_team = team.CrewTeam(llm=real_llm)
    original = crew_team.run

    def run(obs, memory_text="", guardrail=True):
        state["obs"] = obs.model_dump()
        kickoff_that_calls_tools(monkeypatch, state["obs"], regulator_tools=("build_audit_inputs",),
                                 hallucinate=True)
        return original(obs, memory_text, guardrail)
    crew_team.run = run
    firm = AgenticFirm(crew_team)
    m = MobilityModel("Real", Params(seed=42), decide={VG: firm, MM: AdaptiveRival()})
    m.run(3)
    log = firm.log_frame()
    assert not log.audit_matches_python.any() and log.regulator_repaired.all()
    assert not log.regulator_called_all_tools.any() and log.quant_called_all_tools.all()
    assert not log.used_fallback.any()
    assert log.audit_differences.str.contains("equity_ratio").all()
    assert log.audit_differences.str.contains("high_concentration_hubs").all()


# --- wrong numbers inside the Partner's free text are replaced by Python's value --------------
def test_fix_number_only_touches_the_stale_numbers():
    fix = team.fix_number
    assert fix("The equity ratio of 1.0 indicates equal service (ratio 1.0).", {1.0}, 0.948) == \
        "The equity ratio of 0.948 indicates equal service (ratio 0.948)."
    assert fix("ratio 0.8 is above the 0.6 threshold", {0.8}, 0.948) == \
        "ratio 0.948 is above the 0.6 threshold"                        # 0.6 is not stale
    assert fix("11.0 vehicles, 1.05 and 21.0", {1.0}, 0.948) == "11.0 vehicles, 1.05 and 21.0"
    assert fix("ratio 0.80.", {0.8}, 0.948) == "ratio 0.948."           # 2-decimal form, end of sentence
    assert fix("nothing to fix", set(), 0.948) == "nothing to fix"


def test_partner_text_with_the_invented_ratio_is_corrected(monkeypatch, obs, real_llm):
    kickoff_that_calls_tools(monkeypatch, obs, regulator_tools=("build_audit_inputs",), hallucinate=True)
    out = team.run_team(obs, llm=real_llm, verbose=False)
    b = out["brief"]
    right = f"{b.equity_ratio_after:.3f}"
    sdg10 = next(s for s in b.sdgs if s.sdg == 10)
    assert "(0.8)" not in sdg10.justification and right in sdg10.justification
    assert sdg10.metric_value == b.equity_ratio_after
    assert out["narrative_corrected"]


def test_regulator_prompt_puts_the_equity_ratio_step_first(monkeypatch, obs, real_llm):
    spy = {}
    fake_kickoff(monkeypatch, obs, spy=spy)
    team.run_team(obs, llm=real_llm, verbose=False)
    text = spy["tasks"][1].description
    assert text.index("2. sdg_equity_ratio") < text.index("3. hhi_by_hub") < text.index("4. predatory_pricing_detector")
    assert "ONLY source of equity_ratio" in text and "INVALID" in text


# --- discount cliff (the 750-vehicle threshold of the brief) --------------------------------
def test_discount_cliff_compares_profit_with_and_without_the_discount(obs):
    from velogrid.whatif import discount_cliff, simulate
    own = {z["zone"]: z["own_fleet"] for z in obs["zones"]}
    big = {z: v * 1.3 for z, v in own.items()}                     # well above 750 in total
    c = discount_cliff(obs, big)
    total = sum(simulate(obs, big)["fleet"].values())
    assert c["over_threshold"] == (total > c["threshold"])
    if c["over_threshold"]:
        assert c["profit_at_threshold"] is not None
        assert c["gain_at_threshold"] == pytest.approx(c["profit_at_threshold"] - c["profit"], abs=0.02)
        assert "exceeds" in c["note"] and "Discount cliff" in c["note"]
    small = {z: v * 0.5 for z, v in own.items()}
    s = discount_cliff(obs, small)
    assert not s["over_threshold"] and "does not apply" in s["note"] and s["gain_at_threshold"] == 0


def test_regulator_missing_the_cliff_note_gets_it_added_and_is_logged(monkeypatch, obs, real_llm):
    kickoff_that_calls_tools(monkeypatch, obs, omit_cliff_note=True)
    out = team.run_team(obs, llm=real_llm, verbose=False)
    assert "Discount cliff" in out["audit"].notes                  # Python added it
    assert out["cliff_reported"] is False                          # and the failure is logged
    assert out["audit_matches_python"] is True                     # the numbers were fine


def test_honest_regulator_reports_the_cliff(monkeypatch, obs, real_llm):
    kickoff_that_calls_tools(monkeypatch, obs)
    out = team.run_team(obs, llm=real_llm, verbose=False)
    assert out["cliff_reported"] is True and "Discount cliff" in out["audit"].notes


def test_fix_cost_only_touches_amounts_described_as_a_loss():
    t = "Marginal cost of 35 EUR, expected profit 28,400 EUR, profit reduction of 824.15 EUR."
    out = team.fix_cost(t, 1227.46)
    assert "35 EUR" in out and "28,400 EUR" in out
    assert "824.15" not in out and "1,227.46 EUR" in out
    assert team.fix_cost("reduction of 1,227.4 EUR", 1227.46) == "reduction of 1,227.4 EUR"


def test_guardrail_text_keeps_the_true_before_ratio_and_gets_the_true_cost(monkeypatch, breach_obs, real_llm):
    """Regression: the true ratio BEFORE the guardrail was rewritten as the ratio after it,
    and a wrong cost stated by the Partner (824.15 EUR) was left in the summary."""
    for z in breach_obs["zones"]:                     # deeper breach (x0.35): the guardrail has a real cost
        if z["network_position"] == "peripheral":
            z["own_fleet"] *= 0.35 / 0.55
    kickoff_that_calls_tools(
        monkeypatch, breach_obs, proposal=greedy_centre(breach_obs),
        partner_summary="The proposed fleet had equity ratio {before:.3f}, below 0.6. Moving "
                        "vehicles to the periphery gave a profit reduction of 824.15 EUR.")
    out = team.run_team(breach_obs, llm=real_llm, verbose=False)
    b = out["brief"]
    assert b.guardrail_applied and b.guardrail_profit_cost > 0
    before = out["audit"].equity_ratio
    assert f"{before:.3f}" in b.summary                          # the true 'before' number survives
    assert "824.15" not in b.summary and f"{b.guardrail_profit_cost:,.2f} EUR" in b.summary
    assert out["narrative_corrected"]                            # the wrong cost is logged


def test_correct_guardrail_text_is_not_flagged(monkeypatch, breach_obs, real_llm):
    kickoff_that_calls_tools(monkeypatch, breach_obs, proposal=greedy_centre(breach_obs))
    out = team.run_team(breach_obs, llm=real_llm, verbose=False)
    assert not out["narrative_corrected"] and out["audit_matches_python"]
