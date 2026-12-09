"""Run ONE full simulation (T ticks) with VeloGrid's agentic team against MetroMove.

This is the function the experiments (point 17, person 6) call, and the smoke test of
points 10-12:

    from velogrid.run import run_simulation
    r = run_simulation("Real", seed=42, shock_tick=8, guardrail=True, team="crew")
    r.ticks       # market results per tick (Mesa)
    r.zones       # results per tick and hub
    r.agent_log   # one row per tick: tools really called, fallbacks, guardrail, lesson, seconds...
    r.save("results")

From the terminal (a short test with the real LLM, then the full run):

    uv run python -m velogrid.run --team crew --ticks 3
    uv run python -m velogrid.run --team crew --ticks 15 --shock 8
    uv run python -m velogrid.run --team crew --ticks 2 --breach     # exercises the guardrail
    uv run python -m velogrid.run --team baseline --no-guardrail     # no LLM, no cost
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from .agentic_loop import AgenticFirm
from .baseline_team import BaselineTeam
from .metromove_rule import AdaptiveRival
from .simulation import MM, VG, MobilityModel, Params, rule_myopic_cournot

PERIPHERY_SCALE = 0.35      # --breach: peripheral fleets start at 35% of normal -> equity ratio ~0.46 (< 0.6)


@dataclass
class RunResult:
    model: MobilityModel
    firm: AgenticFirm
    ticks: pd.DataFrame
    zones: pd.DataFrame
    agent_log: pd.DataFrame
    rival_log: pd.DataFrame
    meta: dict
    error: Exception | None = None

    @property
    def name(self) -> str:
        m = self.meta
        return (f"{m['team']}_{m['topology']}_s{m['seed']}_"
                f"{'guard' if m['guardrail'] else 'noguard'}_"
                f"{'shock' + str(m['shock_tick']) if m['shock_tick'] is not None else 'noshock'}")

    def save(self, out_dir: str | Path = "results", name: str | None = None) -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = name or self.name
        paths = []
        log = self.agent_log.copy()
        if "allocation" in log:
            log["allocation"] = log["allocation"].map(lambda a: json.dumps(a, ensure_ascii=False))
        for suffix, df in (("ticks", self.ticks), ("zones", self.zones), ("agent_log", log),
                           ("rival_log", self.rival_log)):
            path = out / f"{name}_{suffix}.csv"
            df.to_csv(path, index=False)
            paths.append(path)
        return paths

    def summary(self) -> str:
        log = self.agent_log
        if log.empty:
            return "no ticks were completed"
        cols = [c for c in ("tick", "seconds", "used_fallback", "quant_called_all_tools",
                            "regulator_called_all_tools", "audit_matches_python",
                            "regulator_repaired", "guardrail_applied", "equity_ratio_before",
                            "equity_ratio_after", "guardrail_profit_cost", "expected_profit",
                            "total_fleet") if c in log]
        table = log[cols].round(3).to_string(index=False)
        lines = [table, ""]
        lines.append(f"ticks completed: {len(log)} | time: {log.seconds.sum():.0f}s "
                     f"({log.seconds.mean():.1f}s/tick)")
        if "used_fallback" in log:
            lines.append(f"fallbacks: {int(log.used_fallback.sum())}/{len(log)}")
        for col, label in (("quant_called_all_tools", "Quant called both tools"),
                           ("regulator_called_all_tools", "Regulator called all 3 audit tools"),
                           ("audit_matches_python", "Regulator numbers correct")):
            if col in log:
                lines.append(f"{label}: {int(log[col].fillna(False).sum())}/{len(log)}")
        if "guardrail_applied" in log:
            lines.append(f"guardrail applied: {int(log.guardrail_applied.sum())}/{len(log)} ticks, "
                         f"profit given up: {log.guardrail_profit_cost.sum():,.0f} EUR")
        if self.error is not None:
            lines.append(f"STOPPED BY ERROR: {type(self.error).__name__}: {str(self.error)[:300]}")
        return "\n".join(lines)


class _Timed:
    """Wraps the firm to time each tick and report progress."""

    def __init__(self, firm: AgenticFirm, total: int, progress=None):
        self.firm, self.total, self.progress = firm, total, progress

    def __call__(self, obs: dict):
        start = time.perf_counter()
        out = self.firm(obs)
        seconds = time.perf_counter() - start
        self.firm.log[-1]["seconds"] = seconds
        if self.progress:
            row = self.firm.log[-1]
            self.progress(f"tick {row['tick']}/{self.total} done in {seconds:.1f}s "
                          f"(fallback={row['used_fallback']}, guardrail={row['guardrail_applied']})")
        return out


def run_simulation(topology: str = "Real", seed: int = 42, shock_tick: int | None = 8,
                   guardrail: bool = True, team="baseline", T: int = 15, llm=None,
                   rival="adaptive", params: Params | None = None, breach: bool = False,
                   progress=None, stop_on_error: bool = True, **firm_kwargs) -> RunResult:
    """VeloGrid (agentic firm) vs MetroMove (adaptive rule) for T ticks.

    team: "crew" (LLM agents), "baseline" (same pipeline without LLM) or any object with
          run(obs, memory_text, guardrail) -> TeamOutput.
    guardrail: equity guardrail switched on/off (experiments with / without SDG protection).
    breach: start with peripheral fleets at 55% so the equity guardrail has work to do.
    stop_on_error=False returns the partial result (with .error) instead of raising.
    """
    team_name = team if isinstance(team, str) else type(team).__name__
    if team == "baseline":
        team_obj = BaselineTeam()
    elif team == "crew":
        from .llm_config import get_crew_llm
        from .team import CrewTeam
        team_obj = CrewTeam(llm=llm or get_crew_llm())
    elif hasattr(team, "run"):
        team_obj = team
    else:
        raise ValueError(f"unknown team {team!r}: use 'crew', 'baseline' or an object with .run")

    p = replace(params or Params(), seed=seed, shock_tick=shock_tick, T=T)
    firm = AgenticFirm(team_obj, guardrail=guardrail, **firm_kwargs)
    if callable(rival):                       # any decision function (ablations, other rules)
        rival_fn = rival
    elif rival == "myopic":
        rival_fn = rule_myopic_cournot(p.gamma)
    elif rival == "adaptive":
        rival_fn = AdaptiveRival(p.gamma)
    else:
        raise ValueError(f"unknown rival {rival!r}: use 'adaptive', 'myopic' or a function")
    model = MobilityModel(topology, p, decide={VG: _Timed(firm, T, progress), MM: rival_fn})

    if breach:
        for z in model.zones:
            if model.G.nodes[z]["network_position"] == "peripheral":
                model.q[VG][z] *= PERIPHERY_SCALE
        model.last_market = model.clear()

    error = None
    try:
        model.run(T)
    except Exception as e:                      # keep what was done (long LLM runs are expensive)
        if stop_on_error:
            raise
        error = e

    ticks, zones = model.results()
    log = firm.log_frame()
    meta = {"topology": topology, "seed": seed, "shock_tick": shock_tick, "guardrail": guardrail,
            "team": team_name, "T": T, "rival": rival if isinstance(rival, str) else type(rival).__name__,
            "breach": breach}
    for df in (ticks, zones, log):
        for k, v in meta.items():
            if k not in df:
                df[k] = v
    rival_log = rival_fn.log_frame() if hasattr(rival_fn, "log_frame") else pd.DataFrame()
    return RunResult(model, firm, ticks, zones, log, rival_log, meta, error)


def main(argv=None):
    ap = argparse.ArgumentParser(description="One simulation of VeloGrid's agentic team vs MetroMove")
    ap.add_argument("--team", choices=["crew", "baseline"], default="crew")
    ap.add_argument("--ticks", type=int, default=15)
    ap.add_argument("--topology", choices=["Real", "Radial", "Small-world"], default="Real")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shock", default="8", help="tick of the shock (c2 45->22, cap 1400->1150) or 'none'")
    ap.add_argument("--no-guardrail", action="store_true", help="switch the SDG guardrail off")
    ap.add_argument("--breach", action="store_true", help="start below the 0.6 equity ratio")
    ap.add_argument("--rival", choices=["adaptive", "myopic"], default="adaptive")
    ap.add_argument("--out", default="results", help="folder for the CSV files")
    a = ap.parse_args(argv)

    shock = None if a.shock.lower() == "none" else int(a.shock)
    res = run_simulation(a.topology, a.seed, shock, not a.no_guardrail, a.team, a.ticks,
                         rival=a.rival, breach=a.breach, progress=print, stop_on_error=False)
    print()
    print(res.summary())
    for path in res.save(a.out):
        print("saved", path)
    return res


if __name__ == "__main__":
    main()
