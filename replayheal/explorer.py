"""LLM explorer: a ReAct-style web agent over BrowserGym's accessibility tree.

Used twice: (1) to record the first, expensive run that gets compiled into a
script, and (2) as Tier 2, re-exploring when cheaper repairs fail.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM, Usage

SYSTEM = (
    "You are a web agent completing a task on a small web page. You see the page as an "
    "accessibility tree; each element has a numeric id in [brackets]. Act one step at a time."
)

ACTIONS_HELP = """Available actions (use the element ids from the tree):
  click('12')                     click an element
  fill('14', 'some text')         type text into an input (replaces its content)
  select_option('13', 'Option')   choose an option in a dropdown
  noop()                          do nothing (use only if the task is already done)
Reply in exactly this format:
Thought: <one or two sentences>
Action: <one action>"""


QA_ACTIONS_HELP = """Available actions (use the element ids from the tree):
  click('12')                     click an element (links, buttons, tabs)
  fill('14', 'some text')         type text into an input (replaces its content)
  select_option('13', 'Option')   choose an option in a dropdown
  go_back()                       return to the previous page
  send_msg_to_user('answer')      give your final answer (ends the task; be concise and include units)
Reply in exactly this format:
Thought: <one or two sentences>
Action: <one action>"""

QA_SYSTEM = (
    "You are a web agent answering a question by browsing an online shop. You see the page as an "
    "accessibility tree; each element has a numeric id in [brackets]. Act one step at a time; to search, "
    "fill the search box and then click the search button."
)


def build_prompt(goal: str, axtree: str, history: list[dict], note: str = "", qa: bool = False,
                 limit: int = 6000) -> str:
    hist = ""
    for h in history[-8:]:
        hist += f"- {h['action']}" + (f"  (error: {h['error'][:120]})" if h.get("error") else "") + "\n"
    return (
        f"GOAL: {goal}\n"
        + (f"NOTE: {note}\n" if note else "")
        + f"\nPAGE:\n{axtree[:limit]}\n\n"
        + f"PREVIOUS ACTIONS:\n{hist or '(none)'}\n\n{QA_ACTIONS_HELP if qa else ACTIONS_HELP}"
    )


def parse_reply(text: str) -> tuple[str, str]:
    thought = ""
    m = re.search(r"Thought:\s*(.*)", text)
    if m:
        thought = m.group(1).strip()
    acts = re.findall(r"Action:\s*(.+)", text)
    action = acts[-1].strip().strip("`") if acts else "noop()"
    # models sometimes drop the quotes around the element id: click(12) -> click('12')
    action = re.sub(r"^(click|fill|select_option)\(\s*(\d+)\s*([,)])", r"\1('\2'\3", action)
    return thought, action


@dataclass
class ExploreResult:
    success: bool
    reward: float
    steps: int
    usage: Usage = field(default_factory=Usage)
    transcript: list[dict] = field(default_factory=list)


def explore(ep, llm: LLM, recorder=None, max_steps: int = 8, note: str = "") -> ExploreResult:
    """Run the LLM agent on ``ep`` until the episode ends or ``max_steps`` is reached."""
    usage = Usage()
    history: list[dict] = []
    ep.refresh_obs()  # bids may be stale after drift or replayed steps
    steps = 0
    for steps in range(1, max_steps + 1):
        if ep.reward is not None:
            break
        qa = getattr(ep, "qa", False)
        prompt = build_prompt(ep.goal, ep.axtree_text(), history, note, qa=qa,
                              limit=getattr(ep, "axtree_limit", 6000))
        text, u = llm.complete(prompt, QA_SYSTEM if qa else SYSTEM)
        usage.add(u)
        thought, action = parse_reply(text)
        if recorder is not None:
            _, _, done, error = recorder.act(action, thought)
        else:
            obs, _, done = ep.step(action)
            error = obs.get("last_action_error", "") if obs else ""
        history.append({"thought": thought, "action": action, "error": error})
        if done:
            break
    reward = ep.finish()
    return ExploreResult(reward > 0, reward, steps, usage, history)
