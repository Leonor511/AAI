"""Multi-run agentic consistency (project brief, section 2.2, N >= 3).

Runs the FULL agentic pipeline N times with identical inputs (same topology, seed, shock and
starting state) and measures how much the LLM team agrees with itself:

  decision stability   same decision label (GO / CONDITIONAL GO / NO-GO) and similar fleets
  tool-call accuracy   Quant and Regulator called all their tools
  schema compliance    Pydantic output valid at the first attempt, no fallback to the baseline team
  repairs              how often Python had to correct the Regulator or the Partner's text

With team="baseline" there is no LLM, so every run is identical (stability 1.0): that is the
control. With team="crew" the only source of difference between runs is the LLM.

    uv run python -m velogrid.consistency --team crew --runs 3 --ticks 2 --breach
    uv run python -m velogrid.consistency --team crew --runs 3 --ticks 2 --breach --resume

Each finished run is saved at once (results/consistency_..._run<i>.csv); if the PC stops, repeat
the command with --resume and only the missing runs are executed. If the first tick of a run
falls back to the baseline team the script stops (the LLM is not working).
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .run import RunResult, run_simulation

FLAGS = ("quant_called_all_tools", "regulator_called_all_tools", "schema_ok", "used_fallback",
         "regulator_repaired", "narrative_corrected", "cliff_reported")


def allocation_distance(a: dict, b: dict) -> float:
    """Relative L1 distance between two fleets: 0 = identical, 1 = completely different."""
    zones = set(a) | set(b)
    total = sum(a.values()) + sum(b.values())
    return sum(abs(a.get(z, 0.0) - b.get(z, 0.0)) for z in zones) / total if total else 0.0


@dataclass
class ConsistencyReport:
    logs: list[pd.DataFrame]          # agent_log of each run
    per_tick: pd.DataFrame
    summary: dict
    errors: list[str]

    def save(self, out_dir="results", name="consistency") -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out / f"{name}_per_tick.csv", out / f"{name}_summary.csv",
                 out / f"{name}_runs.csv"]
        self.per_tick.to_csv(paths[0], index=False)
        pd.DataFrame([self.summary]).to_csv(paths[1], index=False)
        pd.concat([lg.assign(run=i + 1) for i, lg in enumerate(self.logs)]).to_csv(paths[2], index=False)
        return paths


def _run_path(out_dir, name, i) -> Path:
    return Path(out_dir) / f"{name}_run{i}.csv"


def _save_run(log: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    log.assign(allocation=log["allocation"].map(json.dumps)).to_csv(path, index=False)


def _load_run(path: Path) -> pd.DataFrame:
    log = pd.read_csv(path)
    log["allocation"] = log["allocation"].map(json.loads)
    return log


class FallbackError(RuntimeError):
    """The first tick of a run fell back to the deterministic team: the LLM is not working."""


def consistency(n_runs: int = 3, T: int = 3, team="baseline", out_dir=None, name="consistency",
                resume: bool = False, abort_on_fallback: bool = True, **kwargs) -> ConsistencyReport:
    """N independent runs with the same inputs. `team` is "crew", "baseline" or a FACTORY
    (callable returning a new team object for each run). kwargs go to run_simulation.

    out_dir/name: every finished run is written to <out_dir>/<name>_run<i>.csv straight away.
    resume=True reuses the runs already saved there (a long LLM run is not lost if the PC stops).
    abort_on_fallback: stop if a run's first tick fell back to the baseline team (LLM not working)."""
    if n_runs < 2:
        raise ValueError("consistency needs at least 2 runs (the brief asks for N >= 3)")
    logs, errors, team_name = [], [], None
    for i in range(1, n_runs + 1):
        path = _run_path(out_dir, name, i) if out_dir else None
        if resume and path is not None and path.exists():
            logs.append(_load_run(path))
            team_name = team_name or str(logs[-1]["team"].iloc[0])
            continue
        t = team() if callable(team) and not isinstance(team, str) else team
        r = run_simulation(team=t, T=T, stop_on_error=False, **kwargs)
        team_name = team_name or r.meta["team"]
        if r.error:
            errors.append(f"run {i}: {r.error}")
        if len(r.agent_log) == 0:
            raise RuntimeError(f"run {i} produced no ticks: {r.error}")
        if path is not None:
            _save_run(r.agent_log, path)
        logs.append(r.agent_log)
        if abort_on_fallback and bool(r.agent_log["used_fallback"].iloc[0]):
            raise FallbackError(
                f"run {i}: the first tick fell back to the deterministic team ({r.agent_log['error'].iloc[0]}). "
                "The LLM is not answering correctly (wrong model? context too small?). Fix it before "
                "repeating; finished runs are kept and can be resumed with resume=True.")
    ticks = min(len(lg) for lg in logs)         # partial runs (quota, errors): compare the common ticks
    logs = [lg.iloc[:ticks].reset_index(drop=True) for lg in logs]

    rows = []
    for k in range(ticks):
        rec = [lg.iloc[k] for lg in logs]
        labels = [r["decision"] for r in rec]
        modal = max(set(labels), key=labels.count)
        dist = [allocation_distance(a["allocation"], b["allocation"])
                for a, b in itertools.combinations(rec, 2)]
        row = {"tick": int(rec[0]["tick"]), "n_runs": n_runs,
               "decision_agreement": labels.count(modal) / n_runs, "modal_decision": modal,
               "allocation_distance": sum(dist) / len(dist),
               "guardrail_agreement": max(sum(bool(r["guardrail_applied"]) for r in rec),
                                          n_runs - sum(bool(r["guardrail_applied"]) for r in rec)) / n_runs}
        for f in FLAGS:
            vals = [r[f] for r in rec if f in r and pd.notna(r[f])]
            row[f] = sum(bool(v) for v in vals) / len(vals) if vals else float("nan")
        rows.append(row)
    per_tick = pd.DataFrame(rows)

    def mean(col):
        return float(per_tick[col].mean()) if col in per_tick and per_tick[col].notna().any() else float("nan")
    tools = per_tick[["quant_called_all_tools", "regulator_called_all_tools"]].mean(axis=1)
    summary = {
        "team": team_name, "runs": n_runs, "ticks_compared": ticks,
        "decision_stability": mean("decision_agreement"),
        "allocation_distance": mean("allocation_distance"),
        "guardrail_agreement": mean("guardrail_agreement"),
        "tool_call_accuracy": float(tools.mean()) if tools.notna().any() else float("nan"),
        "schema_compliance": mean("schema_ok"), "fallback_rate": mean("used_fallback"),
        "regulator_repair_rate": mean("regulator_repaired"),
        "narrative_correction_rate": mean("narrative_corrected"),
        "cliff_reported_rate": mean("cliff_reported"),
        "seconds_per_tick": float(pd.concat([lg.seconds for lg in logs]).mean()),
        "errors": "; ".join(errors)}
    return ConsistencyReport(logs, per_tick, summary, errors)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--team", default="baseline", choices=["baseline", "crew"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ticks", type=int, default=3)
    ap.add_argument("--topology", default="Real")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shock", type=int, default=None, help="shock tick (default: no shock)")
    ap.add_argument("--breach", action="store_true", help="start with an equity breach")
    ap.add_argument("--out", default="results")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the runs already saved in --out (same team/topology/seed/runs)")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="do not stop when the first tick falls back to the baseline team")
    a = ap.parse_args(argv)
    name = f"consistency_{a.team}_{a.topology}_s{a.seed}_{a.runs}runs"
    rep = consistency(a.runs, a.ticks, a.team, out_dir=a.out, name=name, resume=a.resume,
                      abort_on_fallback=not a.allow_fallback, topology=a.topology, seed=a.seed,
                      shock_tick=a.shock, breach=a.breach,
                      progress=lambda m: print(f"  {m}", flush=True))
    print(rep.per_tick.round(3).to_string(index=False))
    print("\n" + "\n".join(f"{k}: {round(v, 3) if isinstance(v, float) else v}"
                           for k, v in rep.summary.items()))
    for p in rep.save(a.out, name):
        print("saved", p)


if __name__ == "__main__":
    main()
