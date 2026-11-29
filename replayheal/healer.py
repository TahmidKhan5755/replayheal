"""Tiered self-healing for a broken script step.

Tier 0  rank candidates with the matcher; take the best if its score clears a threshold
Tier 1  one cheap LLM call: pick the right element from the top-k candidates
Tier 2  hand control to the LLM explorer for the rest of the task

Each tier's pick is executed and checked against the step's postcondition
before we accept it; a failed check escalates to the next tier. When a repair
succeeds, the script is patched (new snapshot and locators) so the next run
uses the repaired version.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from . import dom
from .explorer import explore
from .matcher import HandWeightMatcher, rank
from .replayer import fill_slots, step_value, try_step
from .script import _locators


@dataclass
class HealOutcome:
    ok: bool
    tier: int | None = None
    tokens: int = 0
    llm_calls: int = 0
    dollars: float = 0.0
    takeover: bool = False
    detail: str = ""


def describe(c: dict) -> str:
    bits = [f"<{c['tag']}"]
    if c.get("role"):
        bits.append(f"role={c['role']}")
    if c.get("type"):
        bits.append(f"type={c['type']}")
    if c.get("id"):
        bits.append(f"id={c['id']}")
    bits.append(">")
    s = " ".join(bits)
    for k in ("acc_name", "label", "text", "placeholder", "neighbor_text"):
        if c.get(k):
            s += f' {k}="{c[k][:50]}"'
    return s


def repair_prompt(script, i: int, slots, ranked) -> str:
    done = "\n".join(f"  {j + 1}. {fill_slots(s.intent, slots)}" for j, s in enumerate(script.steps[:i])) or "  (none)"
    step = script.steps[i]
    cands = "\n".join(f"  [{k}] {describe(c)}" for k, (_, c) in enumerate(ranked))
    return (
        f"A recorded browser script stopped working because the page changed.\n"
        f"TASK GOAL: {fill_slots(script.goal, {})}\n"
        f"STEPS ALREADY DONE:\n{done}\n"
        f"STEP TO REPAIR: {fill_slots(step.intent, slots)}\n"
        f"ORIGINAL ELEMENT (before the change): {describe(step.snapshot)}\n\n"
        f"CANDIDATES on the current page:\n{cands}\n\n"
        "Which candidate is the element this step should act on now? If none fits, say none.\n"
        "Reply in this format:\nReason: <one sentence>\nAnswer: <number or none>"
    )


class Healer:
    def __init__(self, tiers=(0, 1, 2), matcher=None, threshold: float = 0.55, repair_llm=None,
                 explore_llm=None, top_k: int = 8, explore_steps: int = 6, record_takeover: bool = False):
        self.tiers = tuple(tiers)
        self.matcher = matcher or HandWeightMatcher()
        self.threshold = threshold
        self.repair_llm = repair_llm
        self.explore_llm = explore_llm
        self.top_k = top_k
        self.explore_steps = explore_steps
        self.patched = None
        self.last_handle = None  # element the last successful Tier-0/1 repair acted on
        # if set, Tier-2 takeovers are recorded so the script can be recompiled from them
        self.record_takeover = record_takeover
        self.takeover_log = None  # (step index, recorded actions) of the last takeover

    def start(self, script):
        self.patched = copy.deepcopy(script)
        self.last_handle = None
        self.takeover_log = None

    def _patch(self, ep, i, handle):
        if self.patched is None:
            return
        try:
            snap = handle.evaluate(dom.SNAPSHOT_ELEMENT)
        except Exception:  # noqa: BLE001
            return
        st = self.patched.steps[i]
        st.snapshot = snap
        st.locators = _locators(snap, st.name_slot)

    def heal(self, script, i: int, ep, slots, reason: str) -> HealOutcome:
        step = script.steps[i]
        value = step_value(step, slots)
        out = HealOutcome(ok=False)
        ranked = []
        try:
            ranked = rank(self.matcher, step, dom.candidates(ep.page), slots)
        except Exception:  # noqa: BLE001
            ranked = []

        # ---------------- Tier 0
        if 0 in self.tiers and ranked:
            out.tier = 0
            score, c = ranked[0]
            if score >= self.threshold:
                h = dom.element_by_index(ep.page, c["__index"])
                ok, why = try_step(ep.page, h, step, value)
                if ok:
                    self._patch(ep, i, h)
                    self.last_handle = h
                    out.ok, out.detail = True, f"t0 score={score:.2f}"
                    return out
                out.detail = f"t0 {why}"
            else:
                out.detail = f"t0 low score {score:.2f}"

        # ---------------- Tier 1
        if 1 in self.tiers and self.repair_llm is not None and ranked and ep.reward is None:
            out.tier = 1
            top = ranked[: self.top_k]
            text, u = self.repair_llm.complete(repair_prompt(script, i, slots, top))
            out.tokens += u.tokens
            out.llm_calls += u.calls
            out.dollars += u.dollars
            m = re.findall(r"Answer:\s*(\d+|none)", text, re.I)
            pick = m[-1].lower() if m else "none"
            if pick != "none" and int(pick) < len(top):
                c = top[int(pick)][1]
                h = dom.element_by_index(ep.page, c["__index"])
                ok, why = try_step(ep.page, h, step, value)
                if ok:
                    self._patch(ep, i, h)
                    self.last_handle = h
                    out.ok, out.detail = True, f"t1 pick={pick}"
                    return out
                out.detail = f"t1 {why}"
            else:
                out.detail = "t1 none"

        # ---------------- Tier 2
        if 2 in self.tiers and self.explore_llm is not None and ep.reward is None:
            t2 = self.takeover(script, i, ep, slots)
            out.tier, out.takeover, out.ok, out.detail = 2, True, t2.ok, t2.detail
            out.tokens += t2.tokens
            out.llm_calls += t2.llm_calls
            out.dollars += t2.dollars
        return out

    def takeover(self, script, i: int, ep, slots, reason: str = "") -> HealOutcome:
        """Tier 2: the LLM explorer finishes the task from step ``i`` on."""
        done = "; ".join(fill_slots(s.intent, slots) for s in script.steps[:i]) or "nothing yet"
        todo = "; ".join(fill_slots(s.intent, slots) for s in script.steps[i:])
        note = (f"Already done: {done}. Remaining plan (the page may have changed, "
                f"e.g. close a popup first): {todo}.")
        if reason:
            note += f" A checker flagged a problem before submitting: {reason} Fix the form before submitting."
        rec = None
        if self.record_takeover:
            from .script import Recorder

            rec = Recorder(ep)
        r = explore(ep, self.explore_llm, recorder=rec, max_steps=self.explore_steps, note=note)
        if rec is not None:
            self.takeover_log = (i, rec.actions)
        return HealOutcome(ok=r.success, tier=2, tokens=r.usage.tokens, llm_calls=r.usage.calls,
                           dollars=r.usage.dollars, takeover=True, detail=f"t2 steps={r.steps} reward={r.reward}")
