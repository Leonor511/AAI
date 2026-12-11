"""Explicit agentic loop (point 12) around a team of agents.

AgenticFirm is the object given to the simulation:

    model = MobilityModel("Real", Params(shock_tick=8),
                          decide={"VeloGrid": AgenticFirm(team), "MetroMove": AdaptiveRival()})

Each call (one tick) does:
  Observe  validate the observation with MarketObservation
  Reflect  compare the PREVIOUS decision's predicted profit with the real one
           (obs.last_total_profit) and write the lesson. It is done at the start
           of the next call because the real profit only shows up then.
  Recall   memory of the last decisions and lessons -> text for the prompts
  Plan/Act the team (Quant -> Regulator -> Managing Partner) returns a TeamOutput;
           if it fails, retry and then use the deterministic fallback
  Update   Python re-checks what the LLM said: projects the fleet to what the
           simulation accepts, enforces the SDG guardrail, recomputes profit cost
           and equity ratio, stores the decision in memory and in the log
"""
from __future__ import annotations

import pandas as pd

from .baseline_team import BaselineTeam
from .memory import DecisionMemory, TickRecord, make_lesson
from .planning import TeamOutput, project_allocation
from .retry import LLMQuotaExhausted, is_quota_exhausted
from .whatif import enforce_guardrail, equity, simulate
from .schemas import ExecutiveBrief, MarketObservation


class AgenticFirm:
    def __init__(self, team, guardrail: bool = True, max_retries: int = 1, memory_size: int = 5,
                 fallback_on_quota: bool = False):
        self.team = team
        self.guardrail = guardrail
        self.max_retries = max_retries
        # If the LLM quota is used up, stop (False) instead of silently playing the whole run
        # with the no-LLM fallback, which would make the experiment results meaningless.
        self.fallback_on_quota = fallback_on_quota
        self.memory = DecisionMemory(memory_size)
        self.fallback = BaselineTeam()
        self.log: list[dict] = []        # one row per tick (agentic metrics, point 18)
        self.outputs: list[TeamOutput] = []

    # -- the loop ---------------------------------------------------------
    def __call__(self, obs_dict: dict) -> dict[str, float]:
        obs = MarketObservation.model_validate(obs_dict)            # Observe
        lesson = self._reflect(obs)                                 # Reflect (previous tick)
        memory_text = self.memory.render()                          # Recall
        out, meta = self._plan_and_act(obs, memory_text)            # Plan + Act
        return self._update(obs, out, meta, lesson)                 # Update

    def _reflect(self, obs: MarketObservation) -> str:
        rec = self.memory.pending(obs.tick - 1)
        if rec is None:
            return ""
        rec.actual_profit = obs.last_total_profit
        rec.lesson = make_lesson(rec, rec.actual_profit)
        return rec.lesson

    def _plan_and_act(self, obs: MarketObservation, memory_text: str):
        errors = []
        for attempt in range(1, self.max_retries + 2):
            try:
                out = self.team.run(obs, memory_text, self.guardrail)
                if not isinstance(out, TeamOutput):
                    raise TypeError("team must return a TeamOutput")
                problems = out.brief.final_allocation.check_against(obs)
                if any("hubs differ" in p for p in problems):
                    raise ValueError("allocation hubs differ from observation hubs")
                if out.brief.final_allocation.firm != obs.firm:
                    raise ValueError("allocation is for the wrong firm")
                return out, {"attempts": attempt, "used_fallback": False,
                             "schema_ok": not errors, "error": errors[0] if errors else None,
                             **getattr(self.team, "last_meta", {})}
            except Exception as e:      # validation error, tool error, timeout, ...
                if is_quota_exhausted(e) and not self.fallback_on_quota:
                    raise LLMQuotaExhausted(
                        f"LLM quota exhausted at tick {obs.tick}; {len(self.log)} ticks were logged. "
                        f"Change model/key or wait for the reset. {str(e)[:200]}") from e
                errors.append(f"{type(e).__name__}: {str(e)[:200]}")
        out = self.fallback.run(obs, memory_text, self.guardrail)
        return out, {"attempts": self.max_retries + 1, "used_fallback": True,
                     "schema_ok": False, "error": errors[0]}

    def _update(self, obs, out: TeamOutput, meta: dict, lesson: str) -> dict[str, float]:
        od = obs.model_dump()
        chosen = out.brief.final_allocation.allocation
        # The LLM can forget the guardrail; Python checks it again (if switched on).
        final = enforce_guardrail(od, chosen) if self.guardrail else dict(chosen)
        forced = final != chosen
        final = project_allocation(final, obs)           # what the simulation will accept
        before, after = simulate(od, out.quant.allocation), simulate(od, final)
        ratio_before = equity(od, before["fleet"])
        applied = bool(self.guardrail and (ratio_before["guardrail_triggered"] or forced
                                           or out.brief.guardrail_applied))
        cost = max(0.0, before["profit"] - after["profit"]) if applied else 0.0
        ratio_after = equity(od, after["fleet"])["equity_ratio"]
        exp = after["profit"]

        final_alloc = out.brief.final_allocation.model_copy(
            update={"tick": obs.tick, "allocation": final, "expected_profit": exp})
        brief: ExecutiveBrief = out.brief.model_copy(update={
            "tick": obs.tick, "final_allocation": final_alloc, "guardrail_applied": applied,
            "guardrail_profit_cost": cost, "equity_ratio_after": ratio_after, "lesson": lesson})
        self.outputs.append(TeamOutput(quant=out.quant, audit=out.audit, brief=brief))

        self.memory.add(TickRecord(tick=obs.tick, decision=brief.decision, expected_profit=exp,
                                   total_fleet=sum(final.values()), guardrail_applied=applied))
        self.log.append({
            "tick": obs.tick, "firm": obs.firm, **meta,
            "tools_used": list(out.quant.tools_used),
            "tool_expected_profit": out.quant.expected_profit, "expected_profit": exp,
            "equity_ratio_before": ratio_before["equity_ratio"], "equity_ratio_after": ratio_after,
            "guardrail_applied": applied, "guardrail_profit_cost": cost,
            "forced_by_python": forced, "decision": brief.decision,
            "total_fleet": sum(final.values()), "allocation": dict(final), "lesson": lesson,
            # the LLM's justification, kept for the coherence analysis of the report
            "summary": brief.summary, "key_risks": " | ".join(brief.key_risks),
            "quant_rationale": out.quant.rationale, "regulator_notes": out.audit.notes})
        return final

    def log_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)
