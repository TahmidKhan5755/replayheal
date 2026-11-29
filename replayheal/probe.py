"""No-LLM consistency probe, run just before the final (committing) step.

For every element the script has acted on so far, and for the element the final
step is about to act on, compare its live attributes with the snapshot stored at
record time. A replay that "worked" but acted on an element whose id, name or
position no longer matches the recording is a candidate silent failure. The
probe's features feed a learned gate that decides when the (paid) verifier runs.
"""
from __future__ import annotations

import math

import numpy as np

from . import dom
from .matcher import HandWeightMatcher, features
from .replayer import fill_slots, primary_handle

PROBE_FEATURES = [
    "n_steps", "n_healed", "max_tier",
    "any_id_mismatch", "any_name_mismatch", "min_label_sim", "min_acc_sim", "min_xpath_sim",
    "max_shift", "min_hand_score", "min_learned_score", "final_missing",
]


def _expected_name(step, slots):
    if step.name_slot and step.name_slot in slots:
        return slots[step.name_slot]
    if step.locators and step.locators[0]["by"] == "role":
        return fill_slots(step.locators[0]["name"], slots)
    return None


def _compare(step, snap, slots, learned):
    st = step.snapshot
    f = features(st, snap, _expected_name(step, slots))
    idx = {k: i for i, k in enumerate(
        ["tag", "id", "name_attr", "classes", "type", "role", "acc_name", "text", "own_text",
         "label", "placeholder", "xpath", "location", "size", "neighbor_text"])}
    return {
        "id_mismatch": float(bool(st.get("id")) and st.get("id") != snap.get("id")),
        "name_mismatch": float(bool(st.get("name_attr")) and st.get("name_attr") != snap.get("name_attr")),
        "label_sim": f[idx["label"]],
        "acc_sim": f[idx["acc_name"]],
        "xpath_sim": f[idx["xpath"]],
        "shift": math.hypot(st.get("x", 0) - snap.get("x", 0), st.get("y", 0) - snap.get("y", 0)),
        "hand": float(HandWeightMatcher().scores(f[None, :])[0]),
        "learned": float(learned.scores(f[None, :])[0]) if learned is not None else float("nan"),
    }


def probe(ep, script, slots, acted: dict, last: int, n_healed: int, max_tier: int, learned=None) -> dict:
    comps = []
    for j, h in acted.items():
        if h is None:
            continue
        try:
            comps.append(_compare(script.steps[j], h.evaluate(dom.SNAPSHOT_ELEMENT), slots, learned))
        except Exception:  # noqa: BLE001  (element detached)
            pass
    final_missing = 1.0
    try:
        h = primary_handle(ep.page, script.steps[last], slots)
        if h is not None:
            comps.append(_compare(script.steps[last], h.evaluate(dom.SNAPSHOT_ELEMENT), slots, learned))
            final_missing = 0.0
    except Exception:  # noqa: BLE001
        pass

    def agg(key, fn, default):
        vals = [c[key] for c in comps if not (isinstance(c[key], float) and np.isnan(c[key]))]
        return float(fn(vals)) if vals else default

    return {
        "n_steps": float(len(script.steps)), "n_healed": float(n_healed), "max_tier": float(max_tier),
        "any_id_mismatch": agg("id_mismatch", max, 0.0), "any_name_mismatch": agg("name_mismatch", max, 0.0),
        "min_label_sim": agg("label_sim", min, 1.0), "min_acc_sim": agg("acc_sim", min, 1.0),
        "min_xpath_sim": agg("xpath_sim", min, 1.0), "max_shift": agg("shift", max, 0.0),
        "min_hand_score": agg("hand", min, 1.0), "min_learned_score": agg("learned", min, 1.0),
        "final_missing": final_missing,
    }
