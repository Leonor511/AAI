"""Point 8: the Pydantic contracts accept good data and reject bad data."""
import json

import pytest
from pydantic import ValidationError

from velogrid.schemas import (ExecutiveBrief, FleetAllocation, MarketObservation,
                              RegulatoryAudit, SDGAssessment)


def test_observation_from_simulation_json(observation_dict):
    # The simulation JSON (through json.dumps, as the LLM receives it) is valid.
    obs = MarketObservation.model_validate_json(json.dumps(observation_dict))
    assert obs.firm == "VeloGrid" and obs.rules.fleet_cap == 1150
    assert obs.zones[0].network_position == "central"


def test_observation_rejects_bad_position(observation_dict):
    observation_dict["zones"][0]["network_position"] = "centre"
    with pytest.raises(ValidationError):
        MarketObservation.model_validate(observation_dict)


def test_observation_rejects_same_firm(observation_dict):
    observation_dict["rival"] = "VeloGrid"
    with pytest.raises(ValidationError):
        MarketObservation.model_validate(observation_dict)


def allocation(**kw):
    data = {"tick": 15, "firm": "VeloGrid", "allocation": {"Trindade": 70.0, "Cerco": 35.0},
            "expected_profit": 5000.0, "tools_used": ["cournot_network_solver"],
            "rationale": "Nash per hub from the solver."}
    data.update(kw)
    return FleetAllocation(**data)


def test_allocation_negative_fleet_rejected():
    with pytest.raises(ValidationError):
        allocation(allocation={"Trindade": -5.0, "Cerco": 10.0})


def test_allocation_check_against_observation(observation_dict):
    obs = MarketObservation.model_validate(observation_dict)
    assert allocation().check_against(obs) == []
    too_big = allocation(allocation={"Trindade": 500.0, "Cerco": 300.0})
    problems = too_big.check_against(obs)
    assert any("fleet cap" in p for p in problems)
    assert any("discount" in p for p in problems)


def audit(**kw):
    data = {"tick": 15, "hhi_by_hub": {"Trindade": 5003.0, "Cerco": 5010.0},
            "equity_ratio": 0.8, "guardrail_triggered": False, "compliant": True}
    data.update(kw)
    return RegulatoryAudit(**data)


def test_audit_valid():
    assert audit().compliant


def test_audit_hhi_out_of_range():
    with pytest.raises(ValidationError):
        audit(hhi_by_hub={"Trindade": 12_000.0})


def test_audit_guardrail_must_match_ratio():
    # Ratio 0.5 < 0.6 but the "LLM" says the guardrail did not fire: rejected.
    with pytest.raises(ValidationError):
        audit(equity_ratio=0.5, guardrail_triggered=False, compliant=False)
    assert audit(equity_ratio=0.5, guardrail_triggered=True, compliant=False).guardrail_triggered


SDGS = [SDGAssessment(sdg=10, name="Reduced Inequalities", justification="Peripheral low-income access."),
        SDGAssessment(sdg=11, name="Sustainable Cities", justification="Sustainable urban mobility.")]


def test_executive_brief_valid():
    brief = ExecutiveBrief(tick=15, decision="CONDITIONAL GO", final_allocation=allocation(),
                           guardrail_applied=True, guardrail_profit_cost=120.0,
                           equity_ratio_after=0.62, sdgs=SDGS,
                           summary="Shift 10 vehicles to Cerco to respect the equity guardrail.")
    # JSON round trip (what CrewAI does with output_pydantic).
    assert ExecutiveBrief.model_validate_json(brief.model_dump_json()) == brief


def test_executive_brief_needs_two_sdgs():
    with pytest.raises(ValidationError):
        ExecutiveBrief(tick=1, decision="GO", final_allocation=allocation(),
                       guardrail_applied=False, equity_ratio_after=0.9,
                       sdgs=[SDGS[0], SDGS[0]], summary="Only one SDG repeated twice.")
