"""Point 10: VeloGrid's team (Quant -> Regulator -> Managing Partner).

Built on the group's work:
  - @tool functions of tools.py (person 3), used as they are;
  - Pydantic contracts of schemas.py (person 3);
  - observation, change limit, fleet cap and market of simulation.py (person 2);
  - network position of each hub (person 1, inside the observation).

Test one tick with a real LLM:   uv run python -m velogrid.team
"""
import json
import re

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

from .baseline_team import build_audit
from .llm_config import get_crew_llm
from .planning import TeamOutput
from .retry import retry_transient
from .schemas import ExecutiveBrief, FleetAllocation, MarketObservation, RegulatoryAudit
from .simulation import MobilityModel, Params
from .tools import (cournot_network_solver, hhi_by_hub, predatory_pricing_detector,
                    sdg_equity_ratio)
# what-if functions (simulate, equity, enforce_guardrail, audit_inputs) moved to
# whatif.py so they work without crewai; imported here so team.simulate etc. still exist.
from .whatif import audit_inputs, enforce_guardrail, equity, simulate


# ---------------------------------------------------------------------------
# 1. What-if functions: see whatif.py (simulate, equity, enforce_guardrail, audit_inputs)
# 2. Only two new tools: what the group's tools do not cover
# ---------------------------------------------------------------------------
QUANT_TOOLS = {"cournot_network_solver", "evaluate_allocation"}
REGULATOR_TOOLS = {"hhi_by_hub", "predatory_pricing_detector", "sdg_equity_ratio"}


def recorded(tool_obj, log: list):
    """Copy of a CrewAI tool that notes every real call in `log` (the original is untouched).
    This is how we know which tools an agent REALLY called (tool-call accuracy, point 18),
    instead of trusting the `tools_used` field the LLM writes."""
    original = tool_obj.func

    def wrapper(*args, **kwargs):
        log.append(tool_obj.name)
        return original(*args, **kwargs)
    return tool_obj.model_copy(update={"func": wrapper})


def unique(names: list) -> list:
    return list(dict.fromkeys(names))


def fix_number(text: str, stale: set, new: float) -> str:
    """Replace the WRONG numbers an agent wrote in free text (e.g. 'ratio 1.0') by the value
    Python computed. Only exact matches of the stale numbers are touched, so '11.0', '1.05'
    or the 0.6 threshold are left alone."""
    forms = sorted({f for v in stale for f in (f"{v:g}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}")},
                   key=len, reverse=True)          # longest first: '1.00' before '1.0' before '1'
    if not forms:
        return text
    pattern = r"(?<![\d.])(?:" + "|".join(re.escape(f) for f in forms) + r")(?!\d|\.\d)"
    return re.sub(pattern, f"{new:.3f}", text)


_COST_WORDS = re.compile(r"(reduc|given up|sacrific|lost|loss|penalt|profit cost|cost of (the )?"
                         r"(guardrail|equity|compliance))", re.I)


def fix_cost(text: str, cost: float) -> str:
    """The Partner sometimes states a wrong profit cost for the guardrail ('profit reduction of
    824.15 EUR' when Python computed 1,227.46). Replace only amounts that are described as a
    reduction/loss/penalty; other amounts (marginal cost, expected profit) are left alone."""
    def sub(m):
        if not _COST_WORDS.search(text[max(0, m.start() - 45):m.start()]):
            return m.group(0)
        value = float(m.group(1).replace(",", ""))
        return m.group(0) if abs(value - cost) <= max(1.0, 0.005 * cost) else f"{cost:,.2f} EUR"
    return re.sub(r"(?<![\d.,])(\d[\d,]*(?:\.\d+)?)\s*EUR", sub, text)


def audit_differences(report: RegulatoryAudit, truth: RegulatoryAudit) -> list[str]:
    """What the Regulator's report gets wrong compared with the deterministic audit."""
    diffs = []
    if abs(report.equity_ratio - truth.equity_ratio) >= 0.01:
        diffs.append("equity_ratio")
    if report.guardrail_triggered != truth.guardrail_triggered:
        diffs.append("guardrail_triggered")
    if set(report.high_concentration_hubs) != set(truth.high_concentration_hubs):
        diffs.append("high_concentration_hubs")
    if ({(f.zone, f.firm) for f in report.predatory_flags}
            != {(f.zone, f.firm) for f in truth.predatory_flags}):
        diffs.append("predatory_flags")
    return diffs


def build_tools(obs: dict) -> dict:
    @tool("evaluate_allocation")
    def evaluate_allocation(allocation: dict[str, float]) -> dict:
        """Expected profit of a fleet (hub -> vehicles) and the fleet that would really be applied."""
        s = simulate(obs, allocation)
        return {"expected_profit": round(s["profit"], 2),
                "applied_fleet": {z: round(v, 2) for z, v in s["fleet"].items()}}

    @tool("build_audit_inputs")
    def build_audit_inputs(allocation: dict[str, float]) -> dict:
        """Ready-made arguments for hhi_by_hub, predatory_pricing_detector and
        sdg_equity_ratio for a VeloGrid fleet (hub -> vehicles). Call it first
        and pass its values to those tools without changing them."""
        return audit_inputs(obs, allocation)

    return {"evaluate": evaluate_allocation, "inputs": build_audit_inputs}


# ---------------------------------------------------------------------------
# 3. Agents, tasks and crew
# ---------------------------------------------------------------------------
def run_team(observation: dict, llm=None, verbose: bool = True, guardrail: bool = True,
             memory: str = "") -> dict:
    """One tick of VeloGrid's team. guardrail=False switches the equity guardrail off
    (experiments with / without SDG protection). memory = text with the last decisions
    and lessons (Recall step of the agentic loop)."""
    obs = MarketObservation.model_validate(observation).model_dump()
    rules = obs["rules"]
    t = build_tools(obs)
    calls = {"quant": [], "regulator": [], "partner": []}      # tools REALLY called, per agent
    llm = llm or get_crew_llm()
    common = dict(llm=llm, verbose=verbose, allow_delegation=False, max_iter=8)

    quant = Agent(role="VeloGrid Quant Strategist",
                  goal="Propose a profitable fleet per hub using only tool results.",
                  backstory="Economist who never calculates by hand.",
                  tools=[recorded(cournot_network_solver, calls["quant"]),
                         recorded(t["evaluate"], calls["quant"])], **common)
    regulator = Agent(role="Municipal Transit Regulator",
                      goal="Audit concentration, predatory pricing and peripheral coverage.",
                      backstory="Strict and independent auditor.",
                      tools=[recorded(t["inputs"], calls["regulator"]),
                             recorded(hhi_by_hub, calls["regulator"]),
                             recorded(predatory_pricing_detector, calls["regulator"]),
                             recorded(sdg_equity_ratio, calls["regulator"])],
                      **common)
    partner = Agent(role="VeloGrid Managing Partner",
                    goal="Take the final fleet decision, respecting the equity guardrail.",
                    backstory="Executive accountable for both profit and equity.",
                    tools=[recorded(t["inputs"], calls["partner"]),
                           recorded(sdg_equity_ratio, calls["partner"]),
                           recorded(t["evaluate"], calls["partner"])], **common)

    solver_args = {"a_by_hub": {z["zone"]: z["a_v"] for z in obs["zones"]}, "b": rules["b"],
                   "c1": rules["marginal_cost"], "c2": rules["rival_marginal_cost"],
                   "fleet_cap": rules["fleet_cap"]}
    recall = (f"Your memory (last decisions and lessons, use it to adjust your plan, "
              f"it contains no new numbers to copy):\n{memory}\n" if memory else "")
    plan = Task(
        description=f"Market observation:\n{json.dumps(obs, ensure_ascii=False)}\n{recall}"
                    f"Call cournot_network_solver with: {json.dumps(solver_args, ensure_ascii=False)}\n"
                    "Then call evaluate_allocation on your VeloGrid fleet. Include every hub. "
                    "expected_profit must come from evaluate_allocation, not from the solver.",
        expected_output="A FleetAllocation.", agent=quant, output_pydantic=FleetAllocation)
    check = Task(
        description="Do these steps IN ORDER, one tool call each, and never skip one:\n"
                    "1. build_audit_inputs with the Quant's fleet (allocation = {hub: vehicles}).\n"
                    "2. sdg_equity_ratio with the 'sdg_equity_ratio' value that step 1 returned. "
                    "This is the ONLY source of equity_ratio: if you did not call it you have no "
                    "ratio and your report is invalid.\n"
                    "3. hhi_by_hub with the 'hhi_by_hub' value of step 1.\n"
                    "4. predatory_pricing_detector with the 'predatory_pricing_detector' value of step 1.\n"
                    "Your report is INVALID unless all three audit tools (2, 3 and 4) were called. "
                    "Fill the RegulatoryAudit ONLY with numbers returned by those tools. Never invent "
                    "or estimate a number:\n"
                    "- equity_ratio, guardrail_triggered, vehicles_to_move_to_periphery = the values "
                    "returned in step 2;\n"
                    "- hhi_by_hub = {hub: the single number 'hhi' of that hub} (just the number);\n"
                    "- high_concentration_hubs = 'alert_hubs' of step 3 (empty list if none);\n"
                    "- predatory_flags = 'flags' of step 4 (empty list if none; fleet_share is "
                    "between 0 and 1).\n"
                    "- notes = the 'note' text of 'discount_cliff' from step 1, copied exactly "
                    "(it says whether the fleet crosses the 750-vehicle discount threshold);\n"
                    "compliant is false if there are predatory flags or the guardrail is triggered.",
        expected_output="A RegulatoryAudit.", agent=regulator, context=[plan],
        output_pydantic=RegulatoryAudit)
    rule = ("If the equity ratio is below 0.6 you MUST move vehicles to peripheral hubs, then "
            "check again with build_audit_inputs and sdg_equity_ratio."
            if guardrail else
            "The equity guardrail is switched OFF in this run: do NOT move vehicles for equity "
            "reasons, only report the ratio.")
    final = Task(
        description=f"Tick {obs['tick']}. Decide the final fleet for every hub. {rule} "
                    "Assess SDG 10 and SDG 11. Mention the discount-threshold note of the Regulator in "
                    "key_risks if the fleet exceeds the threshold. Use the Regulator's numbers exactly as reported and "
                    "never invent a number. Leave 'lesson' empty (the loop writes it). In tools_used "
                    f"list only the tools you really called.\n{recall}",
        expected_output="An ExecutiveBrief.", agent=partner, context=[plan, check],
        output_pydantic=ExecutiveBrief)

    result = Crew(agents=[quant, regulator, partner], tasks=[plan, check, final],
                  process=Process.sequential, verbose=verbose).kickoff()

    outputs = [task.pydantic for task in result.tasks_output]
    if any(o is None for o in outputs):
        raise ValueError("an agent did not respect its Pydantic contract")
    proposal, report, brief = outputs

    hubs = {z["zone"] for z in obs["zones"]}
    for item in (proposal, brief.final_allocation):
        if set(item.allocation) != hubs:
            raise ValueError("wrong or missing hubs in an allocation")

    # Did the Regulator report the right numbers? (tool-call accuracy, point 18)
    # Python recomputes the audit with the same deterministic functions; if the LLM report
    # differs, the report is REPLACED by the correct one and the failure is logged.
    obs_model = MarketObservation.model_validate(obs)
    truth = build_audit(obs_model, proposal.allocation)
    reported_ratio = report.equity_ratio
    differences = audit_differences(report, truth)
    audit_ok = not differences
    repaired = bool(differences)
    cliff_reported = "Discount cliff" in (report.notes or "")
    if repaired:
        report = truth
    elif not cliff_reported:      # the numbers are right but the cliff note is missing: add it
        report = report.model_copy(update={"notes": truth.notes})

    # Guardrail: check the final decision in Python and compute its cost.
    chosen = dict(brief.final_allocation.allocation)
    allocation = enforce_guardrail(obs, chosen) if guardrail else chosen
    forced = allocation != chosen
    before, after = simulate(obs, proposal.allocation), simulate(obs, allocation)
    applied = guardrail and (equity(obs, before["fleet"])["guardrail_triggered"] or forced)
    equity_after = round(equity(obs, after["fleet"])["equity_ratio"], 3)

    # The Managing Partner's text can repeat a wrong number (e.g. the Regulator's invented
    # ratio) or state a wrong guardrail cost: fix them, and keep `tools_used` truthful. A ratio
    # equal to the one BEFORE the guardrail (truth) or AFTER it is a correct number, not a stale one.
    cost = max(0.0, round(before["profit"] - after["profit"], 2)) if applied else 0.0

    def right(v):
        return abs(v - equity_after) < 0.01 or abs(v - truth.equity_ratio) < 0.01
    stale = {v for v in (reported_ratio, *(s_.metric_value for s_ in brief.sdgs if s_.sdg == 10))
             if v is not None and not right(v)}

    def clean(text):
        text = fix_number(text, stale, equity_after)
        return fix_cost(text, cost) if applied and cost > 0 else text
    narrative_wrong = False
    sdgs = []
    for s_ in brief.sdgs:
        if s_.sdg == 10:
            text = clean(s_.justification)
            narrative_wrong |= (text != s_.justification
                                or (s_.metric_value is not None and not right(s_.metric_value)))
            s_ = s_.model_copy(update={"metric_value": equity_after, "justification": text})
        sdgs.append(s_)
    summary = clean(brief.summary)
    narrative_wrong |= summary != brief.summary
    risks = list(brief.key_risks)
    if repaired or narrative_wrong:
        risks = ([f"Predatory pricing flag in {f.zone} ({f.firm})" for f in truth.predatory_flags]
                 + [f"High concentration in {z}" for z in truth.high_concentration_hubs])
        ratio_txt = (f"{truth.equity_ratio:.3f} -> {equity_after:.3f}" if applied
                     else f"{equity_after:.3f}")
        note = (f" [Python check: equity ratio {ratio_txt}, guardrail "
                f"{'applied, profit cost ' + format(cost, ',.2f') + ' EUR' if applied else 'not applied'}.]")
        summary = summary[:2000 - len(note)] + note
    proposal = proposal.model_copy(update={"tools_used": unique(calls["quant"])})
    brief = brief.model_copy(update={
        "final_allocation": brief.final_allocation.model_copy(
            update={"allocation": allocation, "expected_profit": round(after["profit"], 2),
                    "tools_used": unique(calls["partner"])}),
        "guardrail_applied": applied,
        "guardrail_profit_cost": cost,
        "equity_ratio_after": equity_after,
        "sdgs": sdgs, "key_risks": risks, "summary": summary,
        "lesson": "",          # the agentic loop writes it from real data, never the LLM
    })
    return {"proposal": proposal, "audit": report, "brief": brief,
            "forced_by_python": forced, "audit_matches_python": audit_ok,
            "regulator_repaired": repaired, "audit_differences": differences,
            "cliff_reported": cliff_reported,
            "narrative_corrected": narrative_wrong,
            "tools_called": {k: list(v) for k, v in calls.items()},
            "quant_called_all_tools": QUANT_TOOLS <= set(calls["quant"]),
            "regulator_called_all_tools": REGULATOR_TOOLS <= set(calls["regulator"])}


def velogrid_decide(observation: dict) -> dict:
    """Decision function for the simulation: observation -> fleet per hub."""
    return run_team(observation)["brief"].final_allocation.allocation


class CrewTeam:
    """Adapter: lets AgenticFirm (agentic_loop.py) use run_team as its team.

        firm = AgenticFirm(CrewTeam(), guardrail=True)
        MobilityModel("Real", Params(shock_tick=8), decide={"VeloGrid": firm, "MetroMove": AdaptiveRival()})
    """

    def __init__(self, llm=None, verbose: bool = False, attempts: int = 4,
                 wait: float = 5.0, sleep=None):
        self.llm, self.verbose = llm, verbose
        self.attempts, self.wait, self.sleep = attempts, wait, sleep   # transient LLM errors (503...)
        self.last_meta: dict = {}

    def run(self, obs: MarketObservation, memory_text: str = "", guardrail: bool = True) -> TeamOutput:
        out = retry_transient(
            lambda: run_team(obs.model_dump(), self.llm, self.verbose, guardrail, memory_text),
            self.attempts, self.wait, self.sleep)
        self.last_meta = {k: out[k] for k in (
            "forced_by_python", "audit_matches_python", "regulator_repaired",
            "narrative_corrected", "quant_called_all_tools", "regulator_called_all_tools",
            "cliff_reported")}
        self.last_meta["audit_differences"] = ",".join(out["audit_differences"])
        return TeamOutput(quant=out["proposal"], audit=out["audit"], brief=out["brief"])


if __name__ == "__main__":
    obs = MobilityModel("Real", Params(seed=42)).observation("VeloGrid")
    out = retry_transient(
        lambda: run_team(obs),
        on_retry=lambda n, d, e: print(f"[retry {n}] transient LLM error, waiting {d:.0f}s: {str(e)[:80]}"))
    print(out["brief"].model_dump_json(indent=2))
    print("guardrail forced by Python:", out["forced_by_python"])
    print("Regulator numbers correct:", out["audit_matches_python"],
          "| wrong fields:", out["audit_differences"] or "none")
    print("Regulator report replaced by Python:", out["regulator_repaired"])
    print("Tools really called:", out["tools_called"])
    print("Quant called both tools:", out["quant_called_all_tools"],
          "| Regulator called all 3 audit tools:", out["regulator_called_all_tools"])
