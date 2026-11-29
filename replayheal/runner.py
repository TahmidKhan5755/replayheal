"""Experiment runner: record scripts, then replay them under drift for each condition.

Conditions
  naive          replay locators[0] only, no healing
  t0_hand        + Tier 0 with Similo-style hand weights
  t0_learned     + Tier 0 with the learned (leave-one-task-out) matcher
  t01            + Tier 1 (one cheap LLM call) after learned Tier 0
  full           + Tier 2 (explorer takeover) and the pre-commit verifier (verdict logged only)
  full_act       full, but a "no" verdict hands the final step to Tier 2 instead of committing
  full_act_dom   full_act, with field ids/names shown to the verifier
  t01_strong     Tier 0 + Tier 1 with the strong model (does a better repair model help?)
  t012           Tiers 0-2 without the verifier
  t012_probe     t012 plus the no-LLM consistency probe before the final step (features for the gate)
  t2_only        no cheap tiers: any broken step goes straight to the explorer (cascade ablation)
  llm_every_run  no script: the LLM explorer solves every instance from scratch
"""
from __future__ import annotations

import csv
import json
import pathlib
import pickle
import time

from .drift import Drift, all_drifts, validate
from .env import Episode
from .explorer import explore
from .healer import Healer
from .matcher import HandWeightMatcher, LearnedMatcher
from .replayer import Replayer
from .script import Recorder, Script, compile_script
from .tasks import TASKS, resolve_oracle

ROW_FIELDS = [
    "condition", "task", "family", "seed", "drift", "drift_kind", "severity", "reward", "outcome",
    "tokens", "llm_calls", "dollars", "seconds", "max_tier", "goal_parsed", "n_healed", "n_failed",
    "first_fail_reason", "heal_tiers", "verifier_approve", "verifier_reason", "features",
]


# ------------------------------------------------------------------ recording
def _scripted_record(name: str, seed: int = 100):
    """Record the oracle's actions through the Recorder (no LLM) and compile them."""
    task = TASKS[name]
    with Episode(name, seed) as ep:
        rec = Recorder(ep)
        steps = resolve_oracle(ep.page, task, ep.goal)
        bids = [h.get_attribute("bid") for h, _, _ in steps]
        for (h, action, value), bid in zip(steps, bids):
            if ep.reward is not None:
                break
            if task.dismiss_js:
                ep.page.evaluate(task.dismiss_js)
            if action == "fill":
                a = f"fill({json.dumps(bid)}, {json.dumps(value)})"
            elif action == "select":
                a = f"select_option({json.dumps(bid)}, {json.dumps(value)})"
            else:
                a = f"click({json.dumps(bid)})"
            rec.act(a)
            if action == "fill" and task.dismiss_js and ep.reward is None:
                ep.page.evaluate(task.dismiss_js)
                if h.input_value() != value:
                    rec.actions.pop() if rec.actions and rec.actions[-1].bid == bid else None
                    ep.refresh_obs()
                    rec.act(a)
                    ep.page.evaluate(task.dismiss_js)
        reward = ep.finish()
        return compile_script(name, seed, ep.goal, rec.actions, explorer="scripted"), reward


def record(name: str, explorer: str = "llm", llm=None, seeds=(1000, 1001, 1002), max_steps: int = 8):
    """Record one successful run for a task; returns (script or None, info dict)."""
    if explorer == "scripted":
        script, reward = _scripted_record(name)
        return (script if reward > 0 else None), {"task": name, "explorer": "scripted", "reward": reward}
    info = {"task": name, "explorer": llm.model, "attempts": []}
    for seed in seeds:
        with Episode(name, seed) as ep:
            rec = Recorder(ep)
            r = explore(ep, llm, recorder=rec, max_steps=max_steps)
            info["attempts"].append({"seed": seed, "reward": r.reward, "steps": r.steps,
                                     "tokens": r.usage.tokens, "transcript": r.transcript})
            if r.success and rec.actions:
                script = compile_script(name, seed, ep.goal, rec.actions, explorer=llm.model,
                                        explore_tokens=r.usage.tokens)
                return script, info
    return None, info


# ------------------------------------------------------------------ conditions
def load_matchers(path) -> dict:
    p = pathlib.Path(path)
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return pickle.load(f)


def make_condition(cond: str, task: str, models: dict, cheap=None, strong_explore=None) -> Replayer:
    def learned():
        m = models.get(task) or models.get("__all__")
        if m is None:
            raise RuntimeError("learned matcher missing: run scripts/train_matcher.py first")
        return LearnedMatcher(m)

    if cond == "naive":
        return Replayer()
    if cond == "t0_hand":
        return Replayer(Healer(tiers=(0,), matcher=HandWeightMatcher()))
    if cond == "t0_learned":
        return Replayer(Healer(tiers=(0,), matcher=learned(), threshold=0.5))
    if cond == "t01":
        return Replayer(Healer(tiers=(0, 1), matcher=learned(), threshold=0.5, repair_llm=cheap))
    if cond == "t01_strong":
        return Replayer(Healer(tiers=(0, 1), matcher=learned(), threshold=0.5, repair_llm=strong_explore))
    if cond in ("t012", "t012_probe"):
        probe_fn = None
        if cond == "t012_probe":
            from functools import partial

            from .probe import probe
            probe_fn = partial(probe, learned=learned())
        return Replayer(Healer(tiers=(0, 1, 2), matcher=learned(), threshold=0.5, repair_llm=cheap,
                               explore_llm=strong_explore), probe=probe_fn)
    if cond == "t2_only":
        return Replayer(Healer(tiers=(2,), explore_llm=strong_explore))
    if cond in ("full", "full_act", "full_act_dom"):
        from .verifier import Verifier

        return Replayer(Healer(tiers=(0, 1, 2), matcher=learned(), threshold=0.5, repair_llm=cheap,
                               explore_llm=strong_explore), verifier=Verifier(cheap, show_dom=(cond == "full_act_dom")),
                        act_on_verifier=(cond != "full"))
    raise ValueError(cond)


def instances(task: str, n_seeds: int, base_seed: int = 300):
    """(seed, drift, family) triples for a task's test instances."""
    out = []
    for s in range(base_seed, base_seed + n_seeds):
        if TASKS[task].family == "natural":
            out.append((s, Drift("none"), "natural"))
        else:
            out.append((s, Drift("none"), "synthetic"))
            out.extend((s, d, "synthetic") for d in all_drifts(s))
    return out


# ------------------------------------------------------------------ grid
def _read_done(out_csv) -> set:
    p = pathlib.Path(out_csv)
    if not p.exists():
        return set()
    with open(p) as f:
        return {(r["condition"], r["task"], r["seed"], r["drift"]) for r in csv.DictReader(f)}


def _write(out_csv, row: dict):
    p = pathlib.Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_grid(scripts_dir, out_csv, tasks, n_seeds: int, conditions, cheap=None, strong=None,
             models=None, llm_every_run_seeds: int = 1, log=print):
    models = models or {}
    done = _read_done(out_csv)
    for task in tasks:
        sp = pathlib.Path(scripts_dir) / f"{task}.json"
        if not sp.exists():
            log(f"[skip] no script for {task}")
            continue
        script = Script.from_json(sp.read_text())
        for seed, drift, family in instances(task, n_seeds):
            base = {"task": task, "family": family, "seed": seed, "drift": drift.label,
                    "drift_kind": drift.kind, "severity": "" if drift.kind == "none" else drift.severity}
            if drift.kind != "none":
                if ("invalid", task, str(seed), drift.label) in done:
                    continue
                with Episode(task, seed) as ep:
                    ok = validate(ep, TASKS[task], drift)
                if not ok:
                    _write(out_csv, {**base, "condition": "invalid"})
                    done.add(("invalid", task, str(seed), drift.label))
                    continue
            for cond in conditions:
                if (cond, task, str(seed), drift.label) in done:
                    continue
                if cond == "llm_every_run" and seed >= 300 + llm_every_run_seeds:
                    continue
                t0 = time.time()
                with Episode(task, seed) as ep:
                    drift.apply(ep.page)
                    if cond == "llm_every_run":
                        r = explore(ep, strong or cheap)
                        row = {"reward": r.reward, "outcome": "success" if r.success else "loud_failure",
                               "tokens": r.usage.tokens, "llm_calls": r.usage.calls, "dollars": r.usage.dollars,
                               "seconds": time.time() - t0, "max_tier": -1, "goal_parsed": True}
                    else:
                        rep = make_condition(cond, task, models, cheap, strong)
                        row = rep.run(script, ep).as_row()
                row.update(base, condition=cond)
                _write(out_csv, row)
                done.add((cond, task, str(seed), drift.label))
                log(f"{cond:14s} {task:18s} {seed} {drift.label:18s} {row['outcome']}")
