"""Training data for the learned Tier-0 matcher, labeled automatically by drift.

Before drifting a page we tag the oracle's target element for every step with
``data-rh-gt=<step index>``. Drift mutations move or edit nodes but never
recreate them, so after the drift the tag still marks the true target. Every
other compatible candidate is a negative. No human labeling is needed.
"""
from __future__ import annotations

import numpy as np

from . import dom
from .env import Episode
from .matcher import compatible, features
from .replayer import fill_slots
from .tasks import TASKS, resolve_oracle


def pairs_for(script, task_name: str, seed: int, drift):
    """Return (X, y, groups) for one (task instance, drift); empty arrays if unusable."""
    X, y, groups = [], [], []
    task = TASKS[task_name]
    with Episode(task_name, seed) as ep:
        try:
            steps = resolve_oracle(ep.page, task, ep.goal)
        except Exception:  # noqa: BLE001
            return np.zeros((0, 15)), np.zeros(0), []
        if len(steps) != len(script.steps):
            return np.zeros((0, 15)), np.zeros(0), []
        for i, (h, _, _) in enumerate(steps):
            h.evaluate("(e, i) => e.setAttribute('data-rh-gt', String(i))", i)
        if not drift.apply(ep.page):
            return np.zeros((0, 15)), np.zeros(0), []
        slots = script.slots_for(ep.goal) or {}
        cands = dom.candidates(ep.page)
        for i, step in enumerate(script.steps):
            pool = [c for c in cands if compatible(step.action, c)]
            labels = [c["attrs"].get("data-rh-gt") == str(i) for c in pool]
            if not any(labels):
                continue
            expected = None
            if step.name_slot and step.name_slot in slots:
                expected = slots[step.name_slot]
            elif step.locators and step.locators[0]["by"] == "role":
                expected = fill_slots(step.locators[0]["name"], slots)
            gid = f"{task_name}|{seed}|{drift.label}|{i}"
            for c, lab in zip(pool, labels):
                X.append(features(step.snapshot, c, expected))
                y.append(int(lab))
                groups.append(gid)
    if not X:
        return np.zeros((0, 15)), np.zeros(0), []
    return np.stack(X), np.array(y), groups


def top1_accuracy(scores, y, groups) -> float:
    """Fraction of groups (one per step instance) where the top-scored candidate is the true one."""
    best: dict[str, tuple[float, int]] = {}
    for s, lab, g in zip(scores, y, groups):
        if g not in best or s > best[g][0]:
            best[g] = (s, lab)
    return float(np.mean([lab for _, lab in best.values()])) if best else float("nan")
