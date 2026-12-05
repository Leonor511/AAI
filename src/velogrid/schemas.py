"""Pydantic data contracts (point 8): the "common language" between the simulation and the agents.

Flow in each tick:
  Mesa simulation  --(MarketObservation)--> Quant
  Quant            --(FleetAllocation)----> Regulator
  Regulator        --(RegulatoryAudit)----> Managing Partner
  Managing Partner --(ExecutiveBrief)-----> simulation (applies the final allocation)

MarketObservation follows exactly the JSON of model.observation(firm) in the
Part 2 notebook. In a CrewAI Task use: Task(..., output_pydantic=FleetAllocation).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Firm = Literal["VeloGrid", "MetroMove"]
Position = Literal["central", "peripheral"]


# ---------------------------------------------------------------------------
# 1. What the simulation shows the firm (input to the agents)
# ---------------------------------------------------------------------------


class MarketRules(BaseModel):
    """The "rules" block of the observation."""
    marginal_cost: float = Field(..., gt=0, description="Own marginal cost per vehicle (EUR)")
    rival_marginal_cost: float = Field(..., gt=0, description="Rival marginal cost per vehicle (EUR)")
    fleet_cap: int = Field(..., gt=0, description="Municipal cap on total vehicles, both firms")
    discount_threshold: int = Field(..., gt=0, description="Fleet size above which the 15% discount applies")
    discount_rate: float = Field(..., ge=0, le=1, description="Low-income discount rate (0.15)")
    b: float = Field(..., gt=0, description="Demand slope per hub")
    max_change: float = Field(..., ge=0, description="Max relative fleet change per hub per tick")


class ZoneObservation(BaseModel):
    """One entry of the "zones" list of the observation (one hub)."""
    zone: str
    a_v: float = Field(..., ge=0, description="Demand intercept of the hub")
    betweenness: float = Field(..., ge=0, le=1)
    network_position: Position
    low_income_share: float = Field(..., ge=0, le=1)
    metro_departures: int = Field(..., ge=0)
    own_fleet: float = Field(..., ge=0)
    rival_fleet: float = Field(..., ge=0)
    last_price: float = Field(..., ge=0)
    own_rider_share: float = Field(..., ge=0, le=1)
    own_riders: float = Field(..., ge=0)
    own_unserved_frac: float = Field(..., ge=0, le=1)
    last_profit: float = Field(..., description="Can be negative")


class MarketObservation(BaseModel):
    """Market state seen by ONE firm at the start of a tick."""
    tick: int = Field(..., ge=0)
    firm: Firm
    rival: Firm
    rules: MarketRules
    own_total_fleet: float = Field(..., ge=0)
    rival_total_fleet: float = Field(..., ge=0)
    last_total_profit: float
    zones: list[ZoneObservation] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check(self):
        if self.firm == self.rival:
            raise ValueError("firm and rival must be different")
        names = [z.zone for z in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("duplicated zone in observation")
        return self


# ---------------------------------------------------------------------------
# 2. The Quant's proposal
# ---------------------------------------------------------------------------


class FleetAllocation(BaseModel):
    """Fleet per hub that a firm wants to deploy in the next tick."""
    model_config = ConfigDict(extra="forbid")

    tick: int = Field(..., ge=0)
    firm: Firm
    allocation: dict[str, float] = Field(..., description="Hub name -> number of vehicles (>= 0)")
    expected_profit: float = Field(..., description="Profit predicted by the tools (EUR), used later in Reflect")
    tools_used: list[str] = Field(default_factory=list, description="Names of the @tool functions called")
    rationale: str = Field(..., min_length=10, description="Short justification, no new numbers")

    @field_validator("allocation")
    @classmethod
    def _non_negative(cls, v: dict[str, float]):
        if not v:
            raise ValueError("allocation cannot be empty")
        bad = [z for z, q in v.items() if q < 0]
        if bad:
            raise ValueError(f"negative fleet in {bad}")
        return v

    @property
    def total_fleet(self) -> float:
        return sum(self.allocation.values())

    def check_against(self, obs: MarketObservation) -> list[str]:
        """Problems of this allocation given the observation (empty list = OK).
        It does not raise: the Regulator/Managing Partner decides what to do."""
        problems = []
        known = {z.zone for z in obs.zones}
        if set(self.allocation) != known:
            problems.append("allocation hubs differ from observation hubs")
        if self.total_fleet + obs.rival_total_fleet > obs.rules.fleet_cap:
            problems.append("own + rival fleet exceeds the municipal fleet cap")
        if self.total_fleet > obs.rules.discount_threshold:
            problems.append("fleet above discount threshold: 15% discount will apply")
        return problems


# ---------------------------------------------------------------------------
# 3. The Regulator's audit
# ---------------------------------------------------------------------------


class PredatoryFlag(BaseModel):
    zone: str
    firm: Firm
    effective_price: float
    marginal_cost: float
    fleet_share: float = Field(..., ge=0, le=1)


class RegulatoryAudit(BaseModel):
    """Output of the Municipal Regulator (points 13 and 16)."""
    tick: int = Field(..., ge=0)
    hhi_by_hub: dict[str, float] = Field(..., description="Hub -> HHI from the hhi_by_hub tool")
    high_concentration_hubs: list[str] = Field(default_factory=list)
    predatory_flags: list[PredatoryFlag] = Field(default_factory=list)
    equity_ratio: float = Field(..., ge=0, description="From the sdg_equity_ratio tool")
    equity_threshold: float = Field(0.6, gt=0)
    guardrail_triggered: bool
    vehicles_to_move_to_periphery: float = Field(0.0, ge=0)
    compliant: bool
    notes: str = ""

    @field_validator("hhi_by_hub")
    @classmethod
    def _hhi_range(cls, v: dict[str, float]):
        bad = {z: h for z, h in v.items() if not 0 <= h <= 10_000}
        if bad:
            raise ValueError(f"HHI must be between 0 and 10000: {bad}")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        # The LLM cannot "forget" the guardrail: it must match the ratio.
        if self.guardrail_triggered != (self.equity_ratio < self.equity_threshold):
            raise ValueError("guardrail_triggered must equal equity_ratio < equity_threshold")
        if self.compliant and (self.predatory_flags or self.guardrail_triggered):
            raise ValueError("cannot be compliant with predatory flags or an equity breach")
        return self


# ---------------------------------------------------------------------------
# 4. Final decision of the Managing Partner
# ---------------------------------------------------------------------------


class SDGAssessment(BaseModel):
    """One affected SDG (the brief asks for at least two in the executive brief)."""
    sdg: int = Field(..., ge=1, le=17, description="UN SDG number, e.g. 10 or 11")
    name: str
    justification: str = Field(..., min_length=10)
    metric_value: float | None = Field(None, description="e.g. equity ratio")


class ExecutiveBrief(BaseModel):
    """Final decision of each tick + reflection (Reflect/Update of the agentic loop)."""
    tick: int = Field(..., ge=0)
    decision: Literal["GO", "CONDITIONAL GO", "NO-GO"]
    final_allocation: FleetAllocation
    guardrail_applied: bool = Field(..., description="True if fleet was moved to the periphery")
    guardrail_profit_cost: float = Field(0.0, ge=0, description="Profit given up because of the guardrail (EUR)")
    equity_ratio_after: float = Field(..., ge=0)
    sdgs: list[SDGAssessment] = Field(..., min_length=2)
    key_risks: list[str] = Field(default_factory=list)
    lesson: str = Field("", description="Lesson from last tick: predicted vs actual profit")
    summary: str = Field(..., min_length=10, max_length=2000)

    @model_validator(mode="after")
    def _sdgs_distinct(self):
        nums = [s.sdg for s in self.sdgs]
        if len(set(nums)) < 2:
            raise ValueError("at least two different SDGs are required")
        if not self.guardrail_applied and self.guardrail_profit_cost > 0:
            raise ValueError("guardrail_profit_cost > 0 but guardrail not applied")
        return self
