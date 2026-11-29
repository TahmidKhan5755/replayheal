"""Pre-commit verifier: one cheap LLM call before the final (committing) step.

Replay can "succeed" step by step yet be about to submit the wrong thing (a
silent failure, e.g. two fields swapped). Before the last action, the verifier
reads a compact summary of the page state and answers whether submitting now
would satisfy the goal.
"""
from __future__ import annotations

import re

STATE_JS = r"""(showDom) => {
  const area = document.querySelector('#area') || document.body;
  const lines = [];
  const labelOf = (el) => {
    if (el.labels && el.labels.length) return el.labels[0].innerText.trim();
    let n = el.parentElement;
    for (let d = 0; d < 3 && n; d++, n = n.parentElement) {
      if (n.querySelectorAll('input,select,textarea').length !== 1) break;
      const t = (n.innerText || '').replace(/\s+/g, ' ').trim();
      if (t) return t.slice(0, 40);
    }
    return el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.id || '';
  };
  for (const el of area.querySelectorAll('input, select, textarea')) {
    const r = el.getBoundingClientRect(); if (!r.width || !r.height) continue;
    const t = (el.type || '').toLowerCase();
    const dom = showDom ? ` [id=${el.id || '-'} name=${el.getAttribute('name') || '-'}]` : '';
    if (t === 'checkbox' || t === 'radio') lines.push(`${t} "${labelOf(el)}"${dom}: ${el.checked ? 'checked' : 'unchecked'}`);
    else if (el.tagName === 'SELECT') lines.push(`dropdown "${labelOf(el)}"${dom}: ${el.options[el.selectedIndex] ? el.options[el.selectedIndex].text : ''}`);
    else if (!['submit', 'button'].includes(t)) lines.push(`field "${labelOf(el)}"${dom} = "${el.value}"`);
  }
  for (const d of document.querySelectorAll('[role=dialog], #popup, #rh-modal, #rh-banner')) {
    const r = d.getBoundingClientRect();
    if (r.width && r.height && getComputedStyle(d).display !== 'none') lines.push(`dialog visible: "${d.innerText.replace(/\s+/g, ' ').trim().slice(0, 60)}"`);
  }
  return lines.join('\n') || '(no form fields)';
}"""


class Verifier:
    def __init__(self, llm, show_dom: bool = False):
        self.llm = llm
        # also show each field's id/name, so a visible label that no longer matches the field can be caught
        self.show_dom = show_dom

    def check(self, ep, intent: str) -> dict:
        try:
            state = ep.page.evaluate(STATE_JS, self.show_dom)
        except Exception:  # noqa: BLE001
            state = "(unavailable)"
        prompt = (
            f"GOAL: {ep.goal}\n\nCURRENT PAGE STATE:\n{state}\n\n"
            f"NEXT ACTION (final, it submits the task): {intent}\n\n"
            "If this final action is taken now, will the goal be satisfied exactly? "
            "Check every value against the goal" + (", and check that each field's id/name agrees with its visible label" if self.show_dom else "") + ".\nReply with one line of reasoning, then VERDICT: yes or VERDICT: no"
        )
        text, u = self.llm.complete(prompt)
        m = re.findall(r"VERDICT:\s*(yes|no)", text, re.I)
        approve = (m[-1].lower() == "yes") if m else True
        return {"approve": approve, "tokens": u.tokens, "llm_calls": 1, "dollars": u.dollars,
                "reason": text.strip().splitlines()[0][:200] if text.strip() else ""}
