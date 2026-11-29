"""Command-line entry point: ``python -m replayheal {record,replay,analyze}``."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tasks(arg):
    from .tasks import TASKS

    return list(TASKS) if arg == "all" else arg.split(",")


def cmd_record(a):
    from .llm import make_llm
    from .runner import record

    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm(a.model) if a.explorer == "llm" else None
    log = open(out.parent / f"record_log_{out.name}.jsonl", "a")
    for t in _tasks(a.tasks):
        path = out / f"{t}.json"
        if path.exists() and not a.force:
            print(f"[keep] {t}")
            continue
        script, info = record(t, explorer=a.explorer, llm=llm, max_steps=a.max_steps)
        log.write(json.dumps(info) + "\n")
        log.flush()
        if script is None:
            print(f"[FAIL] {t}: no successful run")
            continue
        path.write_text(script.to_json())
        print(f"[ok]   {t}: {len(script.steps)} steps, regex={script.goal_regex[:60]}")
    if llm is not None:
        print(f"LLM usage: {llm.usage}")


def cmd_replay(a):
    from .llm import make_llm
    from .runner import load_matchers, run_grid

    conds = a.conditions.split(",")
    needs_llm = any(c not in ("naive", "t0_hand", "t0_learned") for c in conds)
    cheap = make_llm("cheap") if needs_llm else None
    strong = make_llm("strong") if needs_llm else None
    models = load_matchers(ROOT / "models" / "matcher_loto.pkl")
    run_grid(ROOT / a.scripts_dir, ROOT / a.out, _tasks(a.tasks), a.seeds, conds, cheap, strong,
             models, a.llm_every_run_seeds)
    if cheap:
        print(f"cheap usage: {cheap.usage}\nstrong usage: {strong.usage}")


def cmd_analyze(a):
    from .analysis import analyze

    analyze([ROOT / r for r in a.runs.split(",")], ROOT / "results")


def main(argv=None):
    p = argparse.ArgumentParser(prog="replayheal")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record + compile one script per task")
    r.add_argument("--explorer", choices=["llm", "scripted"], default="llm")
    r.add_argument("--model", choices=["cheap", "strong"], default="strong")
    r.add_argument("--tasks", default="all")
    r.add_argument("--max-steps", type=int, default=8)
    r.add_argument("--force", action="store_true")
    r.add_argument("--out-dir", default="artifacts/scripts", help="where compiled scripts are written")
    r.set_defaults(fn=cmd_record)
    q = sub.add_parser("replay", help="replay scripts under drift for each condition")
    q.add_argument("--tasks", default="all")
    q.add_argument("--seeds", type=int, default=2)
    q.add_argument("--conditions", default="naive,t0_hand,t0_learned,t01,full")
    q.add_argument("--llm-every-run-seeds", type=int, default=1)
    q.add_argument("--out", default="results/runs.csv")
    q.add_argument("--scripts-dir", default="artifacts/scripts", help="compiled scripts to replay")
    q.set_defaults(fn=cmd_replay)
    z = sub.add_parser("analyze", help="tables and figures from runs.csv")
    z.add_argument("--runs", default="results/runs.csv,results/runs_full.csv,results/runs_every.csv,results/runs_abl.csv,results/runs_dom.csv,results/runs_t012.csv",
                   help="comma-separated runs CSVs to merge")
    z.set_defaults(fn=cmd_analyze)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
