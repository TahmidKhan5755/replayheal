"""Compiled scripts: data model, recording, and compilation.

Recording wraps an explorer's BrowserGym actions. Before each action we snapshot
the target element (attributes for Tier-0 matching); after it we record a
postcondition. Compilation turns that trajectory into a ``Script``:

* parameter slots: typed/selected values and goal-named targets that appear in
  the goal text become slots, so the script replays on new task instances;
* locators: an ordered list (role+name, label, text, id, xpath), mirroring what a
  Playwright recorder emits; naive replay uses only the first one;
* intent: a plain-language description of the step, used by Tier-1 repair.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import dom

ACTION_RE = re.compile(r"^\s*(click|fill|select_option|press)\(\s*(['\"])(.*?)\2\s*(?:,\s*(.*))?\)\s*$", re.S)
NAV_RE = re.compile(r"^\s*(go_back|send_msg_to_user)\(\s*(.*?)\s*\)\s*$", re.S)
INTERACTIVE_ROLES = {"button", "link", "textbox", "checkbox", "radio", "combobox", "option", "tab", "slider", "menuitem"}

VISIBLE_COUNT_JS = """() => Array.from((document.querySelector('#area') || document.body).querySelectorAll('*'))
  .filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).length"""


@dataclass
class Step:
    action: str                     # fill | click | select
    value: str | None               # literal value seen at record time
    value_slot: str | None          # slot that supplies the value at replay time
    name_slot: str | None           # slot that supplies the target's name (goal-named targets)
    snapshot: dict                  # element attributes at record time
    locators: list[dict]            # ordered; locators[0] is what naive replay uses
    intent: str
    post: dict                      # postcondition spec
    thought: str = ""               # explorer's reasoning for this step, if any


@dataclass
class Script:
    task: str
    seed: int
    goal: str
    goal_regex: str
    steps: list[Step] = field(default_factory=list)
    explorer: str = "scripted"
    explore_tokens: int = 0

    def slots_for(self, goal: str) -> dict[str, str] | None:
        m = re.fullmatch(self.goal_regex, goal.strip())
        return m.groupdict() if m else None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s: str) -> "Script":
        d = json.loads(s)
        d["steps"] = [Step(**st) for st in d["steps"]]
        return Script(**d)


# ------------------------------------------------------------------ recording
@dataclass
class RecordedAction:
    kind: str
    bid: str
    value: str | None
    snapshot: dict
    post: dict
    thought: str = ""


class Recorder:
    """Wraps an Episode; every successful click/fill/select is recorded."""

    def __init__(self, ep):
        self.ep = ep
        self.actions: list[RecordedAction] = []

    def act(self, action: str, thought: str = ""):
        nav = NAV_RE.match(action)
        if nav:  # element-free actions (question-answering tasks): go_back(), send_msg_to_user('...')
            kind = "go_back" if nav.group(1) == "go_back" else "answer"
            value = None
            if kind == "answer":
                raw = nav.group(2)
                try:
                    value = json.loads(raw) if raw.startswith('"') else raw.strip("'")
                except json.JSONDecodeError:
                    value = raw.strip("'\"")
            obs, reward, done = self.ep.step(action)
            error = obs.get("last_action_error", "") if obs else ""
            if not error:
                self.actions.append(RecordedAction(kind, "", value, {}, {"kind": "none"}, thought))
            return obs, reward, done, error
        m = ACTION_RE.match(action)
        snap = None
        before = None
        kind = bid = value = None
        if m:
            kind, bid = m.group(1), m.group(3)
            try:
                value = json.loads(m.group(4)) if m.group(4) else None
            except json.JSONDecodeError:
                value = m.group(4).strip().strip("'\"")
            if isinstance(value, list):
                value = value[0] if value else None
            try:
                snap = dom.snapshot_by_bid(self.ep.page, bid)
                before = self.ep.page.evaluate(VISIBLE_COUNT_JS)
            except Exception:  # noqa: BLE001
                snap = None
        obs, reward, done = self.ep.step(action)
        error = obs.get("last_action_error", "") if obs else ""
        if m and snap and not error:
            post = self._postcondition(kind, value, snap, before, done)
            k = "select" if kind == "select_option" else kind
            self.actions.append(RecordedAction(k, bid, value, snap, post, thought))
        return obs, reward, done, error

    def _postcondition(self, kind, value, snap, before, done) -> dict:
        if done:
            return {"kind": "none"}
        if kind == "fill":
            return {"kind": "value_equals"}
        if kind == "select_option":
            return {"kind": "selected_equals"}
        if snap.get("role") in ("checkbox", "radio"):
            return {"kind": "checked"}
        try:
            after = self.ep.page.evaluate(VISIBLE_COUNT_JS)
        except Exception:  # noqa: BLE001
            return {"kind": "none"}
        return {"kind": "page_changed"} if after != before else {"kind": "none"}


# ------------------------------------------------------------------ compiling
def _goal_regex(goal: str, slot_values: list[str]) -> tuple[str, dict[str, str]]:
    """Build a regex over the goal with one named group per distinct slot value."""
    goal = goal.strip()
    spans = []  # (start, end, slot_name)
    names: dict[str, str] = {}
    for v in sorted(set(slot_values), key=len, reverse=True):
        if not v:
            continue
        # prefer quoted / word-bounded occurrences
        pat = re.compile(r'(?<=")' + re.escape(v) + r'(?=")|(?<![\w])' + re.escape(v) + r'(?![\w])')
        for mm in pat.finditer(goal):
            s, e = mm.span()
            if any(s < e2 and s2 < e for s2, e2, _ in spans):
                continue
            name = names.setdefault(v, f"s{len(names)}")
            spans.append((s, e, name))
    spans.sort()
    out, pos, seen = [], 0, set()
    for s, e, name in spans:
        out.append(re.escape(goal[pos:s]))
        out.append(f"(?P={name})" if name in seen else f"(?P<{name}>.+?)")
        seen.add(name)
        pos = e
    out.append(re.escape(goal[pos:]))
    return "".join(out), names


def _locators(snap: dict, name_slot: str | None) -> list[dict]:
    locs = []
    name = "{%s}" % name_slot if name_slot else snap.get("acc_name", "")
    if snap.get("role") in INTERACTIVE_ROLES and name:
        locs.append({"by": "role", "role": snap["role"], "name": name})
    if snap.get("label"):
        locs.append({"by": "label", "label": snap["label"]})
    own = snap.get("own_text") or ""
    if own:
        locs.append({"by": "text", "text": "{%s}" % name_slot if name_slot else own})
    if snap.get("id"):
        locs.append({"by": "css", "css": "#" + snap["id"]})
    locs.append({"by": "xpath", "xpath": snap["xpath"]})
    return locs


def _intent(kind: str, snap: dict, value_slot: str | None, value: str | None) -> str:
    if kind == "go_back":
        return "Go back to the previous page"
    if kind == "answer":
        return "Answer the question from the pages visited"
    what = snap.get("role") or snap.get("tag")
    name = snap.get("acc_name") or snap.get("label") or snap.get("placeholder") or ""
    target = f'the {what} "{name}"' if name else f"the {what}"
    if kind == "fill":
        v = f"{{{value_slot}}}" if value_slot else json.dumps(value)
        return f"Type {v} into {target}"
    if kind == "select":
        v = f"{{{value_slot}}}" if value_slot else json.dumps(value)
        return f"Choose {v} in {target}"
    if kind == "press":
        return f"Press {value} in {target}"
    return f"Click {target}"


def compile_script(task: str, seed: int, goal: str, actions: list[RecordedAction],
                   explorer: str = "scripted", explore_tokens: int = 0) -> Script:
    candidates = []
    for a in actions:
        if a.kind == "answer":
            continue  # the answer is read from the page at replay time, never a goal slot
        if a.value:
            candidates.append(a.value)
        nm = a.snapshot.get("acc_name") or ""
        if a.kind == "click" and nm:
            candidates.append(nm)
    in_goal = [v for v in candidates if v and re.search(r'(?<![\w])' + re.escape(v) + r'(?![\w])', goal)]
    regex, names = _goal_regex(goal, in_goal)
    steps = []
    for a in actions:
        value_slot = names.get(a.value) if a.value else None
        nm = a.snapshot.get("acc_name") or ""
        name_slot = names.get(nm) if a.kind == "click" else None
        steps.append(Step(
            action=a.kind, value=a.value, value_slot=value_slot, name_slot=name_slot,
            snapshot=a.snapshot, locators=_locators(a.snapshot, name_slot) if a.snapshot else [],
            intent=_intent(a.kind, a.snapshot, value_slot, a.value), post=a.post, thought=a.thought,
        ))
    return Script(task=task, seed=seed, goal=goal, goal_regex=regex, steps=steps,
                  explorer=explorer, explore_tokens=explore_tokens)
