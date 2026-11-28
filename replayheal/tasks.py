"""Task suite: MiniWoB++ tasks with a hand-written oracle for each.

The oracle serves two purposes:
  1. Drift validation: a drifted page is kept only if the oracle, acting on the
     *same DOM nodes* it resolved before the drift, still earns reward 1. That
     guarantees a mutation changed the page's surface, not the task.
  2. A scripted explorer for testing the compile/replay pipeline without an LLM.

Each oracle step is (js_expression_returning_element, action, value).
``action`` is one of: fill, click, select.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

# --------------------------------------------------------------------- helpers
_OWN_TEXT_JS = (
    "function __own(e){let s='';for(const n of e.childNodes) if(n.nodeType===3) s+=n.textContent;"
    "return s.replace(/\\s+/g,' ').trim();}"
)


def _q(sel: str) -> str:
    return f"document.querySelector({json.dumps(sel)})"


def _button_with_text(text: str, scope: str = "#area") -> str:
    return (
        f"Array.from(document.querySelectorAll({json.dumps(scope + ' button')}))"
        f".find(b => b.textContent.trim() === {json.dumps(text)})"
    )


def _input_near_label(keyword_regex: str) -> str:
    """Text input whose nearby label matches ``keyword_regex`` (layout-agnostic)."""
    return (
        "(() => {" + _OWN_TEXT_JS +
        f"const re = new RegExp({json.dumps(keyword_regex)}, 'i');"
        "const inputs = Array.from(document.querySelectorAll('#area input[type=text], #area input:not([type])'));"
        "for (const inp of inputs) {"
        "  if (re.test(inp.placeholder || '')) return inp;"
        "  let n = inp.parentElement;"
        "  for (let d = 0; d < 4 && n; d++, n = n.parentElement) {"
        "    if (n.querySelectorAll('input').length !== 1) break;"
        "    const hits = Array.from(n.querySelectorAll('*')).concat([n]).filter(x => re.test(__own(x)));"
        "    if (hits.length) return inp;"
        "  }"
        "}"
        "return null; })()"
    )


def _submit_like(words=("Submit", "Search", "Go!")) -> str:
    return (
        "(() => {" + _OWN_TEXT_JS +
        f"const W = {json.dumps(list(words))};"
        "const els = Array.from(document.querySelectorAll('#area *'));"
        "return els.find(e => W.includes(__own(e)) && !e.querySelector('input')) "
        "|| Array.from(document.querySelectorAll('#area input[type=submit], #area input[type=button]'))"
        "   .find(e => W.includes(e.value)) || null; })()"
    )


def _quoted(goal: str) -> list[str]:
    return re.findall(r'"(.*?)"', goal)


# ------------------------------------------------------------------- task spec
@dataclass
class Task:
    name: str
    oracle: Callable[[str], list[tuple[str, str, str | None]]]
    family: str = "synthetic"          # synthetic drift or built-in "natural" drift
    dismiss_js: str | None = None      # run before each oracle step (e.g. close a popup)
    notes: str = ""


def _login(goal):
    u, p = _quoted(goal)[:2]
    return [(_q("#username"), "fill", u), (_q("#password"), "fill", p), (_q("#subbtn"), "click", None)]


def _enter_text(goal):
    return [(_q("#tt"), "fill", _quoted(goal)[0]), (_q("#subbtn"), "click", None)]


def _enter_password(goal):
    p = _quoted(goal)[0]
    return [(_q("#password"), "fill", p), (_q("#verify"), "fill", p), (_q("#subbtn"), "click", None)]


def _click_button(goal):
    return [(_button_with_text(_quoted(goal)[0]), "click", None)]


def _click_option(goal):
    target = re.match(r"Select (.+?) and click Submit\.", goal).group(1)
    radio = (
        "Array.from(document.querySelectorAll('#boxes label'))"
        f".find(l => l.textContent.trim() === {json.dumps(target)}).querySelector('input')"
    )
    return [(radio, "click", None), (_q("#subbtn"), "click", None)]


def _choose_list(goal):
    target = re.match(r"Select (.+?) from the list and click Submit\.", goal).group(1)
    return [(_q("#options"), "select", target), (_button_with_text("Submit"), "click", None)]


def _click_tab(goal):
    target = re.match(r"Click on (Tab #\d+)\.", goal).group(1)
    link = (
        "Array.from(document.querySelectorAll('#area a'))"
        f".find(a => a.textContent.trim() === {json.dumps(target)})"
    )
    return [(link, "click", None)]


def _click_collapsible(goal):
    return [(_q("#area h3"), "click", None), (_q("#subbtn"), "click", None)]


def _movie_search(goal):
    genre, director, year = re.match(
        r"Search for (.+?) movies directed by (.+?) from year (\d+)\.", goal
    ).groups()
    return [
        (_input_near_label("genre"), "fill", genre),
        (_input_near_label("director"), "fill", director),
        (_input_near_label("year|released"), "fill", year),
        (_submit_like(), "click", None),
    ]


TASKS: dict[str, Task] = {
    t.name: t
    for t in [
        Task("login-user", _login),
        Task("enter-text", _enter_text),
        Task("enter-password", _enter_password),
        Task("click-button", _click_button, notes="target button named in the goal"),
        Task("click-option", _click_option, notes="target radio named in the goal"),
        Task("choose-list", _choose_list),
        Task("click-tab", _click_tab),
        Task("click-collapsible", _click_collapsible),
        Task("login-user-popup", _login, family="natural",
             dismiss_js="(() => { const b = document.querySelector('#popup-cancel'); if (b) b.click(); })()",
             notes="random interrupting popup"),
        Task("multi-layouts", _movie_search, family="natural", notes="5 different page layouts"),
        Task("multi-orderings", _movie_search, family="natural", notes="field order shuffled"),
    ]
}


# ------------------------------------------------------------------- execution
def resolve_oracle(page, task: Task, goal: str) -> list[tuple[object, str, str | None]]:
    """Resolve oracle steps to live element handles (before any drift is applied)."""
    out = []
    for js, action, value in task.oracle(goal):
        handle = page.evaluate_handle(js).as_element()
        if handle is None:
            raise RuntimeError(f"oracle could not resolve element for {task.name}: {js[:80]}")
        out.append((handle, action, value))
    return out


def run_resolved(page, task: Task, steps, timeout_ms: int = 2000) -> None:
    """Execute pre-resolved oracle steps on their original DOM nodes."""
    for handle, action, value in steps:
        if task.dismiss_js:
            page.evaluate(task.dismiss_js)
        if action == "fill":
            handle.fill(value, timeout=timeout_ms)
            # a popup may appear on focus and swallow the input: dismiss and retry once
            if task.dismiss_js:
                page.evaluate(task.dismiss_js)
                if handle.input_value() != value:
                    handle.fill(value, timeout=timeout_ms)
                    page.evaluate(task.dismiss_js)
        elif action == "select":
            handle.select_option(label=value, timeout=timeout_ms)
        else:
            handle.click(timeout=timeout_ms)
