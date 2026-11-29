"""Repeat-after-repair: once the agent has paid an LLM to repair a script, do later runs get cheaper?

For every (task, drift) where Tiers 0-2 needed an LLM in the main grid (swaps excluded, plus the
three naturally drifting tasks), the same drifted "site" is visited K times on fresh task instances.
Memory policies (see lifelong.py): static, patch, patch_rerecord.

Usage: python -m replayheal.repeat --runs 5 --out results/repeat.csv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import time

import pandas as pd

from .drift import Drift, validate
from .env import Episode
from .healer import Healer
from .lifelong import recompile_tail
from .llm import make_llm
from .matcher import LearnedMatcher
from .replayer import Replayer
from .runner import load_matchers
from .script import Script
from .tasks import TASKS

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ["policy", "task", "drift", "run", "seed", "outcome", "reward", "tokens", "llm_calls", "dollars",
          "max_tier", "n_healed", "script_steps", "seconds"]


def pairs():
    d = pd.read_csv(ROOT / "results/runs_t012.csv")
    d = d[(d.condition == "t012") & (d.max_tier >= 1) & (d.drift_kind != "swap")]
    out = sorted({(r.task, r.drift) for r in d.itertuples() if TASKS[r.task].family == "synthetic"})
    out += [(t, "none") for t in TASKS if TASKS[t].family == "natural"]
    return out


def to_drift(label: str) -> Drift:
    if label == "none":
        return Drift("none")
    kind, sev = label.split("-")
    return Drift(kind, sev, 1)  # one fixed "site" per pair


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="static,patch,patch_rerecord")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", default="results/repeat.csv")
    a = p.parse_args(argv)
    models = load_matchers(ROOT / "models" / "matcher_loto.pkl")
    cheap, strong = make_llm("cheap"), make_llm("strong")
    out = ROOT / a.out
    done = set()
    if out.exists():
        with open(out) as f:
            done = {(r["policy"], r["task"], r["drift"]) for r in csv.DictReader(f) if r["run"] == str(a.runs - 1)}
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for k, (task, label) in enumerate(pairs()):
            drift = to_drift(label)
            m = models.get(task) or models.get("__all__")
            for policy in a.policies.split(","):
                if (policy, task, label) in done:
                    continue
                script = Script.from_json((ROOT / "artifacts" / "scripts" / f"{task}.json").read_text())
                for r in range(a.runs):
                    seed = 8000 + 10 * k + r
                    row = {"policy": policy, "task": task, "drift": label, "run": r, "seed": seed}
                    if drift.kind != "none":
                        with Episode(task, seed) as ep:
                            if not validate(ep, TASKS[task], drift):
                                w.writerow({**row, "outcome": "invalid"})
                                continue
                    t0 = time.time()
                    with Episode(task, seed) as ep:
                        drift.apply(ep.page)
                        healer = Healer(tiers=(0, 1, 2), matcher=LearnedMatcher(m), threshold=0.5, repair_llm=cheap,
                                        explore_llm=strong, record_takeover=(policy == "patch_rerecord"))
                        res = Replayer(healer).run(script, ep)
                        row.update(outcome=res.outcome, reward=res.reward, tokens=res.tokens,
                                   llm_calls=res.llm_calls, dollars=res.dollars, max_tier=res.max_tier,
                                   n_healed=sum(s.status == "healed" for s in res.steps),
                                   script_steps=len(script.steps), seconds=round(time.time() - t0, 2))
                        if res.outcome == "success" and policy != "static":
                            script = healer.patched
                            if policy == "patch_rerecord" and healer.takeover_log and healer.takeover_log[1]:
                                i, acts = healer.takeover_log
                                script = recompile_tail(script, i, acts, script.slots_for(ep.goal) or {})
                    w.writerow(row)
                    f.flush()
                    print(f"{policy:15s} {task:18s} {label:16s} r{r} {row['outcome']:15s} tok={row['tokens']}", flush=True)
    print("cheap", cheap.usage, "strong", strong.usage)


if __name__ == "__main__":
    main()
