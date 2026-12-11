"""Team of 'agents' made of plain Python (no LLM).

Two uses:
  1. Fallback: if the LLM team fails (invalid JSON, timeout), the loop uses it
     so the simulation never stops. The failure is logged.
  2. Baseline for the experiments (point 17): same pipeline without LLM, to see
     what the LLM adds.

`assemble` also builds the three typed outputs from any allocation, so tests
can feed it with an arbitrary Quant proposal.
"""
from __future__ import annotations

from . import audit, market, whatif
from .planning import TeamOutput, enforce, equity_of, expected_profit, project_allocation
from .schemas import (ExecutiveBrief, FleetAllocation, MarketObservation,
                      PredatoryFlag, RegulatoryAudit, SDGAssessment)

GAMMA = 0.2   # same as Params.gamma


def best_response_allocation(obs: MarketObservation, gamma: float = GAMMA) -> dict[str, float]:
    """Myopic best response to the rival fleet observed in each hub."""
    r = obs.rules
    return {z.zone: market.best_response(z.a_v * (1 + gamma * (z.own_rider_share - 0.5)),
                                         r.marginal_cost, r.b, z.rival_fleet)
            for z in obs.zones}


def build_audit(obs: MarketObservation, alloc: dict[str, float]) -> RegulatoryAudit:
    """Regulator: HHI per hub, predatory pricing in central hubs, equity ratio.
    Inputs come from whatif.audit_inputs (same numbers the LLM Regulator gets)."""
    if obs.firm != "VeloGrid":
        raise ValueError("the team of agents works for VeloGrid")
    r = obs.rules
    ai = whatif.audit_inputs(obs.model_dump(), alloc)
    hhi = audit.hhi_by_hub(**ai["hhi_by_hub"])
    pred = audit.predatory_pricing_check(
        ai["predatory_pricing_detector"]["zones"],
        {"VeloGrid": r.marginal_cost, "MetroMove": r.rival_marginal_cost})
    flags = [PredatoryFlag(zone=f["zone"], firm=f["firm"], effective_price=f["effective_price"],
                           marginal_cost=f["marginal_cost"], fleet_share=f["fleet_share"])
             for f in pred["flags"]]
    eq = audit.equity_ratio(**ai["sdg_equity_ratio"])
    return RegulatoryAudit(
        tick=obs.tick,
        hhi_by_hub={z: h["hhi"] for z, h in hhi["hubs"].items() if h["hhi"] is not None},
        high_concentration_hubs=hhi["alert_hubs"],
        predatory_flags=flags,
        equity_ratio=eq["equity_ratio"], equity_threshold=eq["threshold"],
        guardrail_triggered=eq["guardrail_triggered"],
        vehicles_to_move_to_periphery=eq["vehicles_to_move_to_periphery"],
        compliant=not flags and not eq["guardrail_triggered"],
        notes=ai["discount_cliff"]["note"],
    )


def assemble(obs: MarketObservation, proposal: dict[str, float], guardrail: bool = True,
             tools_used: tuple[str, ...] = (), rationale: str | None = None) -> TeamOutput:
    """Quant -> Regulator -> Managing Partner outputs for a given proposal."""
    plan = project_allocation(proposal, obs)
    quant = FleetAllocation(
        tick=obs.tick, firm=obs.firm, allocation=plan, expected_profit=expected_profit(plan, obs),
        tools_used=list(tools_used),
        rationale=rationale or "Best response to the rival fleet in each hub, limited to the allowed change.")
    rep = build_audit(obs, plan)

    final, applied = enforce(plan, obs) if guardrail and rep.guardrail_triggered else (dict(plan), False)
    cost = max(0.0, expected_profit(plan, obs) - expected_profit(final, obs)) if applied else 0.0
    ratio_after = equity_of(final, obs)["equity_ratio"]

    risks = [f"Predatory pricing flag in {f.zone} ({f.firm})" for f in rep.predatory_flags]
    risks += [f"High concentration in {z}" for z in rep.high_concentration_hubs]
    summary = (f"Tick {obs.tick}: fleet {sum(final.values()):.0f}. Equity ratio "
               f"{rep.equity_ratio:.2f} -> {ratio_after:.2f}"
               + ("; vehicles moved to the periphery." if applied else "."))
    brief = ExecutiveBrief(
        tick=obs.tick,
        decision="CONDITIONAL GO" if (applied or rep.predatory_flags) else "GO",
        final_allocation=quant.model_copy(update={"allocation": final,
                                                  "expected_profit": expected_profit(final, obs)}),
        guardrail_applied=applied, guardrail_profit_cost=cost, equity_ratio_after=ratio_after,
        sdgs=[SDGAssessment(sdg=10, name="Reduced Inequalities", metric_value=ratio_after,
                            justification="Peripheral, lower-income hubs get a fair share of vehicles."),
              SDGAssessment(sdg=11, name="Sustainable Cities and Communities",
                            justification="Fleet is spread so first/last-mile transport reaches the whole city.")],
        key_risks=risks, summary=summary)
    return TeamOutput(quant=quant, audit=rep, brief=brief)


class BaselineTeam:
    """Team without LLM. Interface: run(obs, memory_text, guardrail) -> TeamOutput."""

    def run(self, obs: MarketObservation, memory_text: str = "", guardrail: bool = True) -> TeamOutput:
        return assemble(obs, best_response_allocation(obs), guardrail)
