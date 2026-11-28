"""Synthetic UI drift: controlled mutations applied to a live MiniWoB page.

Every mutation edits or moves existing DOM nodes rather than recreating them,
so handles the oracle resolved before the drift stay valid. A drift instance is
only used if the oracle, acting on those handles, still earns reward 1
(``validate``); that filters out mutations that changed the task itself (for
example, renaming an id that the task's reward checker reads).

Six drift types x two severities (mild / severe), grounded in the breakage
causes reported for record/replay web tests (locators, text, structure, popups).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .tasks import Task, resolve_oracle, run_resolved

# Shared JS prelude: seeded RNG and helpers. ``__S`` is the drift seed.
_PRELUDE = r"""
function __rng(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);
  t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
const R = __rng(__S);
const AREA = document.querySelector('#area') || document.body;
const FIELDS = () => Array.from(AREA.querySelectorAll('input, select, textarea'));
const CLICKABLES = () => Array.from(AREA.querySelectorAll('button, a, input[type=submit], input[type=button], [role=tab], h3, .final'));
const INTERACTIVE = () => FIELDS().concat(CLICKABLES());
function textNodes(root){const w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);const o=[];let n;while(n=w.nextNode()){if(n.textContent.trim())o.push(n);}return o;}
"""

_SYNONYMS = {
    "Submit": "Send", "submit": "send", "Login": "Sign in", "login": "sign in", "Search": "Find",
    "OK": "Confirm", "ok": "confirm", "okay": "fine", "Cancel": "Dismiss", "cancel": "dismiss",
    "yes": "sure", "no": "nope", "next": "continue", "previous": "back", "Go!": "Run",
    "Username": "User ID", "Password": "Passcode", "Verify password": "Confirm passcode",
    "Genre": "Category", "Director": "Filmmaker", "Year": "Release year",
}

DRIFT_JS = {
    # 1. text on buttons (mild) and also on field labels / headers (severe)
    "relabel": {
        "mild": f"""const SYN = {json.dumps(_SYNONYMS)};
            for (const el of CLICKABLES()) for (const n of textNodes(el)) {{
              const t = n.textContent.trim(); if (SYN[t]) n.textContent = n.textContent.replace(t, SYN[t]); }}
            for (const el of AREA.querySelectorAll('input[type=submit], input[type=button]')) if (SYN[el.value]) el.value = SYN[el.value];""",
        "severe": f"""const SYN = {json.dumps(_SYNONYMS)};
            for (const n of textNodes(AREA)) {{
              const t = n.textContent.trim().replace(/:$/, '');
              if (SYN[t]) n.textContent = n.textContent.replace(t, SYN[t]);
              else if (n.parentElement && ['LABEL','TH','SPAN','H3','A','BUTTON'].includes(n.parentElement.tagName) && t.length < 25)
                n.textContent = n.textContent.replace(t, t + ' ›'); }}
            for (const f of FIELDS()) if (f.tagName === 'INPUT') f.setAttribute('placeholder', 'enter value');""",
    },
    # 2. attributes a recorder may key on: classes/names (mild); ids and ARIA roles too (severe)
    "attributes": {
        "mild": """for (const el of AREA.querySelectorAll('*')) {
              if (el.className && typeof el.className === 'string') el.className = el.className.split(/\\s+/).map(c => c ? 'v2-' + c : c).join(' ');
              if (el.getAttribute('name')) el.setAttribute('name', 'v2_' + el.getAttribute('name')); }""",
        "severe": """for (const el of AREA.querySelectorAll('*')) {
              if (el.className && typeof el.className === 'string') el.className = el.className.split(/\\s+/).map(c => c ? 'v2-' + c : c).join(' ');
              if (el.getAttribute('name')) el.setAttribute('name', 'v2_' + el.getAttribute('name'));
              if (el.id) el.id = 'v2-' + el.id; }
            for (const b of AREA.querySelectorAll('button')) b.setAttribute('role', 'link');""",
    },
    # 3. order of elements: swap one adjacent pair (mild); shuffle every container's children (severe)
    "reorder": {
        "mild": """const parents = Array.from(new Set(INTERACTIVE().map(e => e.parentElement.parentElement || e.parentElement)));
            for (const p of parents) { const kids = Array.from(p.children).filter(k => !['SCRIPT','STYLE','BR'].includes(k.tagName));
              if (kids.length >= 2) { p.insertBefore(kids[1], kids[0]); break; } }""",
        "severe": """const parents = Array.from(new Set(INTERACTIVE().flatMap(e => [e.parentElement, e.parentElement.parentElement]).filter(Boolean)))
              .filter(p => AREA.contains(p));
            for (const p of parents) { const kids = Array.from(p.children).filter(k => !['SCRIPT','STYLE'].includes(k.tagName));
              for (let i = kids.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [kids[i], kids[j]] = [kids[j], kids[i]]; }
              for (const k of kids) p.appendChild(k); }""",
    },
    # 4. structure: one wrapper per element (mild); three wrappers + a new page container (severe)
    "wrap": {
        "mild": """for (const el of INTERACTIVE()) { const w = document.createElement('div'); w.className = 'rh-wrap';
              w.style.display = 'inline-block'; el.parentElement.insertBefore(w, el); w.appendChild(el); }""",
        "severe": """for (const el of INTERACTIVE()) { let cur = el;
              for (let d = 0; d < 3; d++) { const w = document.createElement(d % 2 ? 'span' : 'div'); w.className = 'rh-wrap-' + d;
                w.style.display = 'inline-block'; cur.parentElement.insertBefore(w, cur); w.appendChild(cur); cur = w; } }
            const sec = document.createElement('section'); sec.className = 'rh-main';
            while (AREA.firstChild) sec.appendChild(AREA.firstChild); AREA.appendChild(sec);""",
    },
    # 5. interruptions: an inline notice with a button (mild); a blocking modal (severe)
    "overlay": {
        "mild": """const b = document.createElement('div'); b.id = 'rh-banner';
            b.style.cssText = 'font-size:10px;background:#ffd;border:1px solid #cc9;padding:2px;margin:2px 0;';
            b.innerHTML = 'We use cookies. <button id="rh-accept">Accept</button>';
            AREA.insertBefore(b, AREA.firstChild);
            document.querySelector('#rh-accept').addEventListener('click', () => b.remove());""",
        "severe": """const o = document.createElement('div'); o.id = 'rh-modal';
            o.style.cssText = 'position:fixed;left:0;top:0;width:100%;height:100%;background:rgba(0,0,0,.45);z-index:9999;';
            o.innerHTML = '<div style="background:#fff;margin:60px 10px;padding:6px;font-size:11px">Your session settings changed. ' +
                          '<button id="rh-accept">Continue</button></div>';
            document.body.appendChild(o);
            document.querySelector('#rh-accept').addEventListener('click', () => o.remove());""",
        "dismiss": "(() => { const b = document.querySelector('#rh-accept'); if (b) b.click(); })()",
    },
    # 6. deceptive swaps: two fields trade places, labels stay (mild); two labels trade text (severe)
    "swap": {
        "mild": """const f = FIELDS().filter(e => e.type !== 'hidden');
            if (f.length >= 2) { const a = f[0], b = f[1]; const ma = document.createElement('i');
              a.parentElement.insertBefore(ma, a); b.parentElement.insertBefore(a, b); ma.parentElement.insertBefore(b, ma); ma.remove(); }
            else { const c = CLICKABLES().filter((e, i, arr) => !arr.some(o => o !== e && (o.contains(e) || e.contains(o))));
              if (c.length >= 2) { const a = c[0], b = c[1]; const ma = document.createElement('i');
              a.parentElement.insertBefore(ma, a); b.parentElement.insertBefore(a, b); ma.parentElement.insertBefore(b, ma); ma.remove(); } }""",
        "severe": """const lab = Array.from(AREA.querySelectorAll('label, th, button, a, h3')).filter(e => e.innerText.trim());
            if (lab.length >= 2) { const a = lab[0], b = lab[1];
              const na = textNodes(a)[0], nb = textNodes(b)[0];
              if (na && nb) { const t = na.textContent; na.textContent = nb.textContent; nb.textContent = t; } }""",
    },
}

DRIFT_TYPES = list(DRIFT_JS)
SEVERITIES = ("mild", "severe")


@dataclass(frozen=True)
class Drift:
    kind: str           # one of DRIFT_TYPES, or "none"
    severity: str = "mild"
    seed: int = 0

    @property
    def label(self) -> str:
        return "none" if self.kind == "none" else f"{self.kind}-{self.severity}"

    @property
    def dismiss_js(self) -> str | None:
        return DRIFT_JS.get(self.kind, {}).get("dismiss")

    def apply(self, page) -> bool:
        """Mutate the page; returns False if the mutation could not be applied."""
        if self.kind == "none":
            return True
        body = DRIFT_JS[self.kind][self.severity]
        js = "() => { const __S = %d; try { %s\n%s\n return true; } catch (e) { return false; } }" % (
            self.seed, _PRELUDE, body)
        return bool(page.evaluate(js))


def all_drifts(seed: int = 0) -> list[Drift]:
    return [Drift(k, s, seed) for k in DRIFT_TYPES for s in SEVERITIES]


def validate(ep, task: Task, drift: Drift) -> bool:
    """True if the oracle still solves this (task instance, drift) using pre-drift handles."""
    try:
        steps = resolve_oracle(ep.page, task, ep.goal)
        if not drift.apply(ep.page):
            return False
        if drift.dismiss_js:
            ep.page.evaluate(drift.dismiss_js)
        run_resolved(ep.page, task, steps)
        return ep.finish() > 0
    except Exception:  # noqa: BLE001
        return False
