"""Replay a compiled script on a (possibly drifted) page, healing broken steps.

Outcomes (per run):
  success        task reward > 0
  loud_failure   some step could not be executed or verified, even after healing
  silent_failure every step reported OK, yet the task reward is <= 0
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from . import dom
from .script import VISIBLE_COUNT_JS, Script, Step

SLOT_RE = re.compile(r"\{(s\d+)\}")
ACTION_TIMEOUT_MS = 1500


def fill_slots(text: str, slots: dict[str, str]) -> str:
    return SLOT_RE.sub(lambda m: slots.get(m.group(1), m.group(0)), text)


def step_value(step: Step, slots: dict[str, str]) -> str | None:
    if step.value_slot and step.value_slot in slots:
        return slots[step.value_slot]
    return step.value


# ---------------------------------------------------------------- locators
def resolve_locator(page, loc: dict, slots: dict[str, str], cands: list[dict] | None = None):
    """Return the list of element handles matching a locator (strict replay wants exactly one)."""
    by = loc["by"]
    if by == "css":
        return [h for h in page.query_selector_all(loc["css"]) if h.is_visible()]
    if by == "xpath":
        return [h for h in page.query_selector_all("xpath=" + loc["xpath"]) if h.is_visible()]
    def match(cs):
        if by == "role":
            name = fill_slots(loc["name"], slots)
            return [c for c in cs if c["role"] == loc["role"] and c["acc_name"] == name]
        if by == "label":
            return [c for c in cs if c["label"] == loc["label"] and c["tag"] in ("input", "select", "textarea")]
        if by == "text":
            text = fill_slots(loc["text"], slots)
            return [c for c in cs if c["own_text"] == text]
        return []

    hits = match(cands if cands is not None else dom.candidates(page))
    if not hits and cands is None:
        # not in the task area: look at the whole page (e.g. a dialog attached to <body>)
        hits = match(dom.candidates(page, "body"))
    return [dom.element_by_index(page, c["__index"], c.get("__scope", "wrap")) for c in hits]


def primary_handle(page, step: Step, slots):
    hits = resolve_locator(page, step.locators[0], slots)
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------ act & verify
def perform(handle, step: Step, value: str | None):
    if step.action == "fill":
        handle.fill(value or "", timeout=ACTION_TIMEOUT_MS)
    elif step.action == "select":
        handle.select_option(label=value, timeout=ACTION_TIMEOUT_MS)
    elif step.action == "press":
        handle.press(value or "Enter", timeout=ACTION_TIMEOUT_MS)
    else:
        handle.click(timeout=ACTION_TIMEOUT_MS)


def check_post(page, handle, step: Step, value: str | None, before_count: int | None) -> bool:
    kind = step.post.get("kind", "none")
    try:
        if kind == "value_equals":
            return handle.input_value() == (value or "")
        if kind == "selected_equals":
            return handle.evaluate("e => e.options[e.selectedIndex].text") == value
        if kind == "checked":
            return handle.is_checked()
        if kind == "page_changed":
            return page.evaluate(VISIBLE_COUNT_JS) != before_count
    except Exception:  # noqa: BLE001  (element detached, page navigated, ...)
        return False
    return True


def try_step(page, handle, step: Step, value) -> tuple[bool, str]:
    """Execute one step on a resolved handle and check its postcondition."""
    if handle is None:
        return False, "not_found"
    try:
        before = page.evaluate(VISIBLE_COUNT_JS)
        perform(handle, step, value)
    except Exception as e:  # noqa: BLE001
        return False, f"action_error:{type(e).__name__}"
    try:
        page.wait_for_load_state("domcontentloaded", timeout=5000)  # a click may navigate (multi-page sites)
    except Exception:  # noqa: BLE001
        pass
    if not check_post(page, handle, step, value, before):
        return False, "postcondition_failed"
    return True, "ok"


# ------------------------------------------------------------------- replay
@dataclass
class StepLog:
    index: int
    status: str          # ok | healed | failed | skipped
    reason: str = ""
    tier: int | None = None
    tokens: int = 0
    seconds: float = 0.0


@dataclass
class ReplayResult:
    task: str
    seed: int
    reward: float = 0.0
    outcome: str = ""
    steps: list[StepLog] = field(default_factory=list)
    tokens: int = 0
    llm_calls: int = 0
    dollars: float = 0.0
    seconds: float = 0.0
    max_tier: int = -1
    goal_parsed: bool = True
    verifier: dict | None = None
    features: dict | None = None

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("steps")
        d["n_healed"] = sum(s.status == "healed" for s in self.steps)
        d["n_failed"] = sum(s.status == "failed" for s in self.steps)
        d["first_fail_reason"] = next((s.reason for s in self.steps if s.status != "ok"), "")
        d["heal_tiers"] = ",".join(str(s.tier) for s in self.steps if s.status in ("healed", "failed") and s.tier is not None)
        d["features"] = json.dumps(d.pop("features")) if self.features is not None else ""
        v = d.pop("verifier") or {}
        d["verifier_approve"] = v.get("approve")
        d["verifier_reason"] = v.get("reason", "")
        return d


def _capture(ep, pages: dict, limit: int = 4000):
    try:
        text = ep.page.inner_text("body")[:limit]
        pages.setdefault((ep.page.url, hash(text)), f"URL: {ep.page.url}\n{text}")
    except Exception:  # noqa: BLE001
        pass


class Replayer:
    def __init__(self, healer=None, verifier=None, act_on_verifier: bool = False, probe=None, reader=None,
                 escalate_on_na: bool = False):
        self.healer = healer
        self.verifier = verifier
        # if True, a "no" verdict before the final step hands control to Tier 2 instead of committing
        self.act_on_verifier = act_on_verifier
        # optional no-LLM consistency probe, run before the final step (see probe.py)
        self.probe = probe
        # question-answering tasks: reader(goal, page_texts) -> (answer, usage) for the final "answer" step;
        # without a reader the recorded answer is replayed verbatim (an answer cache)
        self.reader = reader
        # question answering: when the reader finds no answer in the replayed pages, hand over to Tier 2
        self.escalate_on_na = escalate_on_na

    def run(self, script: Script, ep) -> ReplayResult:
        t0 = time.time()
        res = ReplayResult(task=script.task, seed=ep.seed)
        slots = script.slots_for(ep.goal)
        if slots is None:
            res.goal_parsed = False
            slots = {}
        aborted = False
        if self.healer is not None and hasattr(self.healer, "start"):
            self.healer.start(script)
        last = len(script.steps) - 1
        acted = {}  # step index -> element handle the step acted on (None after a Tier-2 takeover)
        pages = {}  # (url, text) of pages seen, for the reader
        qa = getattr(ep, "qa", False)
        for i, step in enumerate(script.steps):
            if ep.reward is not None:  # the episode already ended early
                res.steps.append(StepLog(i, "skipped", "episode_ended"))
                continue
            if qa:
                _capture(ep, pages)
            value = step_value(step, slots)
            if step.action == "go_back":
                try:
                    ep.page.go_back(wait_until="domcontentloaded", timeout=5000)
                    res.steps.append(StepLog(i, "ok"))
                    continue
                except Exception as e:  # noqa: BLE001
                    res.steps.append(StepLog(i, "failed", f"action_error:{type(e).__name__}"))
                    aborted = True
                    break
            if step.action == "answer":
                if self.reader is not None:
                    text, u = self.reader(ep.goal, list(pages.values()))
                    res.tokens += u.tokens
                    res.llm_calls += u.calls
                    res.dollars += u.dollars
                    if (self.escalate_on_na and text.strip().upper().startswith("N/A") and self.healer is not None
                            and getattr(self.healer, "explore_llm", None) is not None):
                        # the replayed pages do not contain the answer: a free, explicit failure signal
                        th = time.time()
                        t2 = self.healer.takeover(script, i, ep, slots,
                                                  "The pages visited so far do not contain the answer.")
                        res.tokens += t2.tokens
                        res.llm_calls += t2.llm_calls
                        res.dollars += t2.dollars
                        res.max_tier = max(res.max_tier, 2)
                        res.steps.append(StepLog(i, "healed" if t2.ok else "failed", "reader_na", 2, t2.tokens,
                                                 time.time() - th))
                        aborted = not t2.ok
                        break
                else:
                    text = step.value or ""
                ep.send_answer(text)
                res.steps.append(StepLog(i, "ok"))
                continue
            if self.probe is not None and i == last and res.features is None:
                try:
                    res.features = self.probe(ep, script, slots, acted, last,
                                              sum(s.status == "healed" for s in res.steps), res.max_tier)
                except Exception:  # noqa: BLE001
                    res.features = None
            if self.verifier is not None and i == last and res.verifier is None:
                res.verifier = self.verifier.check(ep, fill_slots(step.intent, slots))
                res.tokens += res.verifier["tokens"]
                res.llm_calls += res.verifier["llm_calls"]
                res.dollars += res.verifier["dollars"]
                if (self.act_on_verifier and not res.verifier["approve"] and self.healer is not None
                        and getattr(self.healer, "explore_llm", None) is not None):
                    th = time.time()
                    t2 = self.healer.takeover(script, i, ep, slots, res.verifier.get("reason", ""))
                    res.tokens += t2.tokens
                    res.llm_calls += t2.llm_calls
                    res.dollars += t2.dollars
                    res.max_tier = max(res.max_tier, 2)
                    res.steps.append(StepLog(i, "healed" if t2.ok else "failed", "verifier_rejected", 2,
                                             t2.tokens, time.time() - th))
                    aborted = not t2.ok
                    break
            handle = primary_handle(ep.page, step, slots)
            ok, reason = try_step(ep.page, handle, step, value)
            if ok:
                acted[i] = handle
                res.steps.append(StepLog(i, "ok"))
                continue
            if self.healer is None:
                res.steps.append(StepLog(i, "failed", reason))
                aborted = True
                break
            th = time.time()
            heal = self.healer.heal(script, i, ep, slots, reason)
            res.tokens += heal.tokens
            res.llm_calls += heal.llm_calls
            res.dollars += heal.dollars
            res.max_tier = max(res.max_tier, heal.tier if heal.tier is not None else -1)
            res.steps.append(StepLog(i, "healed" if heal.ok else "failed", reason, heal.tier, heal.tokens,
                                     time.time() - th))
            acted[i] = getattr(self.healer, "last_handle", None) if not heal.takeover else None
            if not heal.ok:
                aborted = True
                break
            if heal.takeover:  # Tier 2 re-explored the rest of the task
                break
        res.reward = ep.finish()
        if res.reward > 0:
            res.outcome = "success"
        elif aborted:
            res.outcome = "loud_failure"
        else:
            res.outcome = "silent_failure"
        res.seconds = time.time() - t0
        return res
