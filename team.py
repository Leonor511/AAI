"""VeloGrid's team (Quant -> Regulator -> Managing Partner).
Test one tick with a real LLM:   uv run python -m velogrid.team
"""
import json
from dataclasses import replace

import networkx as nx
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

from . import audit
from .llm_config import get_crew_llm
from .market import apply_fleet_cap
from .schemas import ExecutiveBrief, FleetAllocation, MarketObservation, RegulatoryAudit
from .simulation import MM, VG, MobilityModel, Params, clear_market, limit_change
from .tools import (cournot_network_solver, hhi_by_hub, predatory_pricing_detector,
                    sdg_equity_ratio)


# ---------------------------------------------------------------------------
# 1. "What if" with the simulation's own functions (no formula is rewritten)
# ---------------------------------------------------------------------------
def simulate(obs: dict, allocation: dict) -> dict:
    """What happens if VeloGrid asks for this fleet (MetroMove keeps its fleet)."""
    rules = obs["rules"]
    p = replace(Params(), b_zone=rules["b"], discount_threshold=rules["discount_threshold"],
                discount_rate=rules["discount_rate"], max_change=rules["max_change"])
    zones = {z["zone"]: z for z in obs["zones"]}
    own = {z: d["own_fleet"] for z, d in zones.items()}
    wanted = {z: max(0.0, float(allocation.get(z, own[z]))) for z in zones}
    q, _ = apply_fleet_cap({VG: limit_change(own, wanted, p),
                            MM: {z: d["rival_fleet"] for z, d in zones.items()}}, rules["fleet_cap"])

    G = nx.Graph()   # links only matter for unserved riders, not for price or profit
    G.add_nodes_from((z, {"a_v": d["a_v"]}) for z, d in zones.items())
    riders = {VG: {z: d["own_riders"] for z, d in zones.items()}, MM: {z: 0.0 for z in zones}}
    shares = {VG: {z: d["own_rider_share"] for z, d in zones.items()},
              MM: {z: 1 - d["own_rider_share"] for z, d in zones.items()}}
    low = {f: {z: d["low_income_share"] for z, d in zones.items()} for f in (VG, MM)}
    market = clear_market(G, q, riders, low, shares, p,
                          {VG: rules["marginal_cost"], MM: rules["rival_marginal_cost"]})
    return {"fleet": q[VG], "rival": q[MM], "profit": market["firms"][VG]["profit"],
            "price": {z: {f: market["zones"][z][f]["eff_price"] for f in (VG, MM)} for z in zones}}


def equity(obs: dict, fleet: dict) -> dict:
    return audit.equity_ratio(fleet, {z["zone"]: z["a_v"] for z in obs["zones"]},
                              {z["zone"]: z["network_position"] for z in obs["zones"]})


def enforce_guardrail(obs: dict, allocation: dict) -> dict:
    """If the fleet still breaks the 0.6 ratio, move vehicles to the periphery."""
    fleet = simulate(obs, allocation)["fleet"]
    result = equity(obs, fleet)
    if not result["guardrail_triggered"]:
        return allocation
    x = result["vehicles_to_move_to_periphery"]
    central = sum(fleet[z] for z in result["central_zones"])
    periphery = sum(fleet[z] for z in result["peripheral_zones"])
    n = len(result["peripheral_zones"])
    moved = {z: q * (1 - x / central) if z in result["central_zones"]
             else q + (x * q / periphery if periphery else x / n)
             for z, q in fleet.items()}
    # The change limit may block the increase in the periphery: reduce the centre more.
    for _ in range(50):
        if not equity(obs, simulate(obs, moved)["fleet"])["guardrail_triggered"]:
            break
        moved = {z: q * 0.97 if z in result["central_zones"] else q for z, q in moved.items()}
    return moved


# ---------------------------------------------------------------------------
# 2. Only two new tools: what the group's tools do not cover
# ---------------------------------------------------------------------------
def audit_inputs(obs: dict, allocation: dict) -> dict:
    """Arguments of the three audit tools of tools.py, for a given VeloGrid fleet."""
    s = simulate(obs, allocation)
    fleet = {z: round(v, 2) for z, v in s["fleet"].items()}
    position = {z["zone"]: z["network_position"] for z in obs["zones"]}
    return {
        "hhi_by_hub": {"fleets": {z: [fleet[z], round(s["rival"][z], 2)] for z in fleet}},
        "predatory_pricing_detector": {
            "zones": [{"zone": z, "network_position": position[z],
                       "fleet": {VG: fleet[z], MM: round(s["rival"][z], 2)},
                       "effective_price": {f: round(s["price"][z][f], 2) for f in (VG, MM)}}
                      for z in fleet],
            "cost_velogrid": obs["rules"]["marginal_cost"],
            "cost_metromove": obs["rules"]["rival_marginal_cost"]},
        "sdg_equity_ratio": {"fleet": fleet, "position": position,
                             "demand": {z["zone"]: z["a_v"] for z in obs["zones"]}},
    }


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
def run_team(observation: dict, llm=None, verbose: bool = True) -> dict:
    obs = MarketObservation.model_validate(observation).model_dump()
    rules = obs["rules"]
    t = build_tools(obs)
    llm = llm or get_crew_llm()
    common = dict(llm=llm, verbose=verbose, allow_delegation=False, max_iter=8)

    quant = Agent(role="VeloGrid Quant Strategist",
                  goal="Propose a profitable fleet per hub using only tool results.",
                  backstory="Economist who never calculates by hand.",
                  tools=[cournot_network_solver, t["evaluate"]], **common)
    regulator = Agent(role="Municipal Transit Regulator",
                      goal="Audit concentration, predatory pricing and peripheral coverage.",
                      backstory="Strict and independent auditor.",
                      tools=[t["inputs"], hhi_by_hub, predatory_pricing_detector, sdg_equity_ratio],
                      **common)
    partner = Agent(role="VeloGrid Managing Partner",
                    goal="Take the final fleet decision, respecting the equity guardrail.",
                    backstory="Executive accountable for both profit and equity.",
                    tools=[t["inputs"], sdg_equity_ratio, t["evaluate"]], **common)

    solver_args = {"a_by_hub": {z["zone"]: z["a_v"] for z in obs["zones"]}, "b": rules["b"],
                   "c1": rules["marginal_cost"], "c2": rules["rival_marginal_cost"],
                   "fleet_cap": rules["fleet_cap"]}
    plan = Task(
        description=f"Market observation:\n{json.dumps(obs, ensure_ascii=False)}\n"
                    f"Call cournot_network_solver with: {json.dumps(solver_args, ensure_ascii=False)}\n"
                    "Then call evaluate_allocation on your VeloGrid fleet. Include every hub. "
                    "expected_profit must come from evaluate_allocation, not from the solver.",
        expected_output="A FleetAllocation.", agent=quant, output_pydantic=FleetAllocation)
    check = Task(
        description="Call build_audit_inputs on the Quant's fleet, then hhi_by_hub, "
                    "predatory_pricing_detector and sdg_equity_ratio with those arguments. "
                    "Report exactly what they return. compliant is false if there are predatory "
                    "flags or the guardrail is triggered.",
        expected_output="A RegulatoryAudit.", agent=regulator, context=[plan],
        output_pydantic=RegulatoryAudit)
    final = Task(
        description=f"Tick {obs['tick']}. Decide the final fleet for every hub. If the equity ratio "
                    "is below 0.6 you MUST move vehicles to peripheral hubs, then check again with "
                    "build_audit_inputs and sdg_equity_ratio. Assess SDG 10 and SDG 11.",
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
    true_ratio = equity(obs, simulate(obs, proposal.allocation)["fleet"])["equity_ratio"]
    audit_ok = abs(report.equity_ratio - true_ratio) < 0.01

    # Guardrail: check the final decision in Python and compute its cost.
    chosen = dict(brief.final_allocation.allocation)
    allocation = enforce_guardrail(obs, chosen)
    forced = allocation != chosen
    before, after = simulate(obs, proposal.allocation), simulate(obs, allocation)
    applied = equity(obs, before["fleet"])["guardrail_triggered"] or forced
    brief = brief.model_copy(update={
        "final_allocation": brief.final_allocation.model_copy(
            update={"allocation": allocation, "expected_profit": round(after["profit"], 2)}),
        "guardrail_applied": applied,
        "guardrail_profit_cost": max(0.0, round(before["profit"] - after["profit"], 2)) if applied else 0.0,
        "equity_ratio_after": round(equity(obs, after["fleet"])["equity_ratio"], 3),
    })
    return {"proposal": proposal, "audit": report, "brief": brief,
            "forced_by_python": forced, "audit_matches_python": audit_ok}


def velogrid_decide(observation: dict) -> dict:
    """Decision function for the simulation: observation -> fleet per hub."""
    return run_team(observation)["brief"].final_allocation.allocation


if __name__ == "__main__":
    obs = MobilityModel("Real", Params(seed=42)).observation("VeloGrid")
    out = run_team(obs)
    print(out["brief"].model_dump_json(indent=2))
    print("guardrail forced by Python:", out["forced_by_python"])
    print("Regulator numbers correct:", out["audit_matches_python"])
