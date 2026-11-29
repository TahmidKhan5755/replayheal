"""Drift over time: does the agent get cheaper as it repairs its own script?

A "site" drifts cumulatively: version v applies the first v drifts of a seeded,
per-sequence list (one drift type per version, random severity). At each version
the task is run twice on fresh instances. Memory policies:

  static          always replay the original script (repairs are forgotten)
  patch           keep Tier-0/1 repairs: the repaired element's snapshot and locators
  patch_rerecord  also recompile the script tail from a successful Tier-2 takeover,
                  so a step the explorer had to invent (e.g. closing a popup) is kept
  llm_every_run   no script; the explorer solves every run (reference)

Usage: python -m replayheal.lifelong --policies static,patch --out results/lifelong.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import random
import time
from dataclasses import dataclass

from .drift import SEVERITIES, DRIFT_TYPES, Drift, validate
from .env import Episode
from .explorer import explore
from .healer import Healer
from .llm import make_llm
from .matcher import LearnedMatcher
from .replayer import Replayer
from .runner import load_matchers
from .script import Script, Step, _intent, _locators
from .tasks import TASKS

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ["policy", "task", "seq", "version", "run", "seed", "drift", "outcome", "reward", "tokens", "llm_calls",
          "dollars", "max_tier", "n_healed", "script_steps", "seconds"]


@dataclass(frozen=True)
class CompositeDrift:
    parts: tuple

    @property
    def label(self):
        return "+".join(d.label for d in self.parts) or "none"

    @property
    def kind(self):
        return "composite" if self.parts else "none"

    @property
    def dismiss_js(self):
        js = [d.dismiss_js for d in self.parts if d.dismiss_js]
        return ";".join(js) if js else None

    def apply(self, page):
        return all(d.apply(page) for d in self.parts)


def sequence(seq_seed: int, versions: int) -> list[CompositeDrift]:
    rng = random.Random(seq_seed)
    kinds = DRIFT_TYPES[:]
    rng.shuffle(kinds)
    parts, out = [], []
    for v in range(versions):
        parts.append(Drift(kinds[v % len(kinds)], rng.choice(SEVERITIES), seq_seed))
        out.append(CompositeDrift(tuple(parts)))
    return out


def recompile_tail(script: Script, i: int, actions, slots: dict) -> Script:
    """Keep steps before ``i`` and replace the rest with the explorer's recorded actions."""
    inv = {v: k for k, v in slots.items() if v}
    tail = []
    for a in actions:
        value_slot = inv.get(a.value) if a.value else None
        nm = a.snapshot.get("acc_name") or ""
        name_slot = inv.get(nm) if a.kind == "click" else None
        tail.append(Step(action=a.kind, value=a.value, value_slot=value_slot, name_slot=name_slot,
                         snapshot=a.snapshot, locators=_locators(a.snapshot, name_slot),
                         intent=_intent(a.kind, a.snapshot, value_slot, a.value), post=a.post, thought=a.thought))
    new = copy.deepcopy(script)
    new.steps = new.steps[:i] + tail
    return new


def run_sequence(policy, task, seq, versions, runs, models, cheap, strong, writer, log=print):
    script = Script.from_json((ROOT / "artifacts" / "scripts" / f"{task}.json").read_text())
    m = models.get(task) or models.get("__all__")
    for v, drift in enumerate(sequence(1000 * seq + 7, versions), start=1):
        for r in range(runs):
            seed = 5000 + 100 * seq + 10 * v + r
            with Episode(task, seed) as ep:
                valid = validate(ep, TASKS[task], drift)
            row = {"policy": policy, "task": task, "seq": seq, "version": v, "run": r, "seed": seed,
                   "drift": drift.label}
            if not valid:
                writer({**row, "outcome": "invalid"})
                continue
            t0 = time.time()
            with Episode(task, seed) as ep:
                drift.apply(ep.page)
                if policy == "llm_every_run":
                    e = explore(ep, strong)
                    row.update(outcome="success" if e.success else "loud_failure", reward=e.reward,
                               tokens=e.usage.tokens, llm_calls=e.usage.calls, dollars=e.usage.dollars,
                               max_tier=-1, n_healed=0, script_steps=0)
                else:
                    healer = Healer(tiers=(0, 1, 2), matcher=LearnedMatcher(m), threshold=0.5, repair_llm=cheap,
                                    explore_llm=strong, record_takeover=(policy == "patch_rerecord"))
                    res = Replayer(healer).run(script, ep)
                    row.update(outcome=res.outcome, reward=res.reward, tokens=res.tokens, llm_calls=res.llm_calls,
                               dollars=res.dollars, max_tier=res.max_tier,
                               n_healed=sum(s.status == "healed" for s in res.steps), script_steps=len(script.steps))
                    if res.outcome == "success" and policy in ("patch", "patch_rerecord"):
                        script = healer.patched
                        if policy == "patch_rerecord" and healer.takeover_log and healer.takeover_log[1]:
                            i, acts = healer.takeover_log
                            script = recompile_tail(script, i, acts, script.slots_for(ep.goal) or {})
            row["seconds"] = round(time.time() - t0, 2)
            writer(row)
            log(f"{policy:15s} {task:18s} seq{seq} v{v} r{r} {row['outcome']:15s} tok={row.get('tokens', 0)}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="static,patch,patch_rerecord,llm_every_run")
    p.add_argument("--tasks", default="synthetic")
    p.add_argument("--seqs", type=int, default=3)
    p.add_argument("--versions", type=int, default=5)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--out", default="results/lifelong.csv")
    a = p.parse_args(argv)
    tasks = [t for t in TASKS if TASKS[t].family == "synthetic"] if a.tasks == "synthetic" else a.tasks.split(",")
    models = load_matchers(ROOT / "models" / "matcher_loto.pkl")
    cheap, strong = make_llm("cheap"), make_llm("strong")
    out = ROOT / a.out
    done = set()
    if out.exists():
        from collections import Counter

        with open(out) as f:
            n = Counter((r["policy"], r["task"], r["seq"]) for r in csv.DictReader(f))
        done = {k for k, c in n.items() if c >= a.versions * a.runs}
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()

        def writer(row):
            w.writerow(row)
            f.flush()

        for policy in a.policies.split(","):
            for task in tasks:
                for seq in range(a.seqs):
                    if (policy, task, str(seq)) in done:
                        continue  # finished sequences are skipped; a partial one is rerun (analysis keeps the last rows)
                    run_sequence(policy, task, seq, a.versions, a.runs, models, cheap, strong, writer)
    print(json.dumps({"cheap": cheap.usage.__dict__, "strong": strong.usage.__dict__}))


if __name__ == "__main__":
    main()
