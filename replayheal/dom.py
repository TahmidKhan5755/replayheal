"""In-page JavaScript helpers: element snapshots and candidate enumeration.

A *snapshot* is the set of attributes ReplayHeal stores for every element a
compiled step touches. Tier-0 healing compares these attributes against every
candidate element on the drifted page (Similo-style multi-attribute matching).
"""
from __future__ import annotations

# Shared JS: compute a snapshot dict for an element. Defined once and injected.
_SNAPSHOT_FN = r"""
const __rh_skip_attrs = new Set(['bid', 'browsergym_visibility_ratio', 'browsergym_set_of_marks', 'style']);
function __rh_implicitRole(el) {
  const t = el.tagName.toLowerCase();
  const type = (el.getAttribute('type') || '').toLowerCase();
  if (t === 'button') return 'button';
  if (t === 'a' && el.hasAttribute('href')) return 'link';
  if (t === 'select') return 'combobox';
  if (t === 'textarea') return 'textbox';
  if (t === 'option') return 'option';
  if (t === 'input') {
    if (['button', 'submit', 'reset', 'image'].includes(type)) return 'button';
    if (type === 'checkbox') return 'checkbox';
    if (type === 'radio') return 'radio';
    if (type === 'range') return 'slider';
    return 'textbox';
  }
  if (/^h[1-6]$/.test(t)) return 'heading';
  return '';
}
function __rh_ownText(el) {
  let s = '';
  for (const n of el.childNodes) if (n.nodeType === 3) s += n.textContent;
  return s.replace(/\s+/g, ' ').trim();
}
function __rh_labelText(el) {
  try {
    if (el.labels && el.labels.length) return el.labels[0].innerText.replace(/\s+/g, ' ').trim();
  } catch (e) {}
  const lb = el.getAttribute('aria-labelledby');
  if (lb) { const r = document.getElementById(lb); if (r) return r.innerText.trim(); }
  // nearest preceding text in the same row / paragraph (common in MiniWoB forms)
  // (text of the closest container holding only this field, minus the field's own text)
  const own = (el.innerText || '').replace(/\s+/g, ' ').trim();
  let row = el.parentElement;
  for (let depth = 0; row && depth < 3; depth++, row = row.parentElement) {
    if (row.querySelectorAll('input,select,textarea,button').length !== 1) break;
    let txt = (row.innerText || '').replace(/\s+/g, ' ').trim();
    if (own) txt = txt.replace(own, ' ').replace(/\s+/g, ' ').trim();
    if (txt && txt.length <= 60) return txt;
  }
  return '';
}
function __rh_xpath(el) {
  const parts = [];
  for (; el && el.nodeType === 1 && el.tagName.toLowerCase() !== 'html'; el = el.parentElement) {
    let i = 1;
    for (let s = el.previousElementSibling; s; s = s.previousElementSibling) if (s.tagName === el.tagName) i++;
    parts.unshift(el.tagName.toLowerCase() + '[' + i + ']');
  }
  return '/html/' + parts.join('/');
}
function __rh_snapshot(el) {
  const r = el.getBoundingClientRect();
  const attrs = {};
  for (const a of el.attributes) if (!__rh_skip_attrs.has(a.name)) attrs[a.name] = a.value;
  const role = el.getAttribute('role') || __rh_implicitRole(el);
  const text = (el.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const label = __rh_labelText(el);
  const isInputButton = el.tagName === 'INPUT' && ['button', 'submit'].includes((el.type || '').toLowerCase());
  const isField = ['SELECT', 'TEXTAREA'].includes(el.tagName) || (el.tagName === 'INPUT' && !isInputButton);
  const name = (el.getAttribute('aria-label') || label || (isInputButton ? el.value : '') || (isField ? '' : text) ||
                el.getAttribute('placeholder') || el.getAttribute('title') || '').trim();
  const parent = el.parentElement;
  let neighbor = parent ? (parent.innerText || '').replace(/\s+/g, ' ').trim() : '';
  if (text && neighbor.includes(text)) neighbor = neighbor.replace(text, ' ').replace(/\s+/g, ' ').trim();
  return {
    tag: el.tagName.toLowerCase(),
    id: el.id || '',
    name_attr: el.getAttribute('name') || '',
    classes: (el.getAttribute('class') || '').trim(),
    type: (el.getAttribute('type') || '').toLowerCase(),
    role: role,
    acc_name: name.slice(0, 80),
    text: text,
    own_text: __rh_ownText(el).slice(0, 80),
    label: label.slice(0, 80),
    placeholder: el.getAttribute('placeholder') || '',
    xpath: __rh_xpath(el),
    x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
    neighbor_text: neighbor.slice(0, 80),
    attrs: attrs,
    visible: r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden',
  };
}
"""

SNAPSHOT_BY_BID = _SNAPSHOT_FN + r"""
(bid) => {
  const el = document.querySelector('[bid="' + bid + '"]');
  return el ? __rh_snapshot(el) : null;
}
"""

SNAPSHOT_ELEMENT = _SNAPSHOT_FN + r"""
(el) => __rh_snapshot(el)
"""

# Candidate elements Tier 0 may consider on a (possibly drifted) page.
CANDIDATES = _SNAPSHOT_FN + r"""
(scope) => {
  const area = (scope === 'body' ? null : document.querySelector('#wrap')) || document.body;
  const out = [];
  const all = area.querySelectorAll('*');
  let idx = 0;
  for (const el of all) {
    idx++;
    const t = el.tagName.toLowerCase();
    if (['script', 'style', 'br', 'html', 'body', 'svg', 'path'].includes(t)) continue;
    if (['wrap', 'area', 'query', 'reward-display'].includes(el.id)) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    const interactive = ['input', 'button', 'select', 'textarea', 'a', 'option', 'label'].includes(t) ||
                        el.hasAttribute('role') || el.hasAttribute('onclick') ||
                        getComputedStyle(el).cursor === 'pointer';
    const own = __rh_ownText(el);
    if (!interactive && !(own && own.length <= 40)) continue;
    const s = __rh_snapshot(el);
    s.__index = idx;
    out.push(s);
  }
  return out;
}
"""

# Resolve a candidate (by its document-order index from CANDIDATES) to an element.
ELEMENT_BY_INDEX = r"""
([idx, scope]) => {
  const area = (scope === 'body' ? null : document.querySelector('#wrap')) || document.body;
  const all = area.querySelectorAll('*');
  return all[idx - 1] || null;
}
"""


def snapshot_by_bid(page, bid: str) -> dict | None:
    return page.evaluate(SNAPSHOT_BY_BID, bid)


def candidates(page, scope: str = "wrap") -> list[dict]:
    """Visible candidate elements inside the task area ("wrap") or the whole page ("body")."""
    out = page.evaluate(CANDIDATES, scope)
    for c in out:
        c["__scope"] = scope
    return out


def element_by_index(page, idx: int, scope: str = "wrap"):
    h = page.evaluate_handle(ELEMENT_BY_INDEX, [idx, scope])
    return h.as_element()
