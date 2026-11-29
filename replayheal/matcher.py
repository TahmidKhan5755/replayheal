"""Tier 0: multi-attribute element matching (no LLM).

Given the snapshot a compiled step stored at record time and every candidate
element on the (drifted) page, score each candidate by how similar it is. Two
scorers share one feature extractor:

* ``HandWeightMatcher``: a fixed weighted sum, in the style of Similo
  (Nass et al., 2023), the baseline from the web-testing literature;
* ``LearnedMatcher``: logistic regression trained on drift-labeled pairs
  (``pairs.py``), so the weights reflect which attributes survive drift.
"""
from __future__ import annotations

import math
import pickle
from difflib import SequenceMatcher

import numpy as np

FEATURES = [
    "tag", "id", "name_attr", "classes", "type", "role", "acc_name", "text", "own_text",
    "label", "placeholder", "xpath", "location", "size", "neighbor_text",
]

HAND_WEIGHTS = {
    "tag": 1.5, "id": 1.5, "name_attr": 1.5, "classes": 0.5, "type": 1.0, "role": 1.0,
    "acc_name": 1.5, "text": 1.5, "own_text": 1.0, "label": 1.5, "placeholder": 0.5,
    "xpath": 0.5, "location": 0.5, "size": 0.5, "neighbor_text": 1.5,
}

NON_TEXT_TYPES = {"checkbox", "radio", "button", "submit", "reset", "image", "range", "hidden", "file", "color"}


def _sim(a: str, b: str) -> float:
    a, b = (a or "").lower().strip(), (b or "").lower().strip()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _eq(a, b) -> float:
    return 1.0 if (a or "") == (b or "") else 0.0


def _jaccard(a: str, b: str) -> float:
    sa, sb = set((a or "").split()), set((b or "").split())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _xpath_sim(a: str, b: str) -> float:
    ta, tb = (a or "").strip("/").split("/"), (b or "").strip("/").split("/")
    return SequenceMatcher(None, ta, tb).ratio()


def features(stored: dict, cand: dict, expected_name: str | None = None) -> np.ndarray:
    """Similarity of a candidate to the stored snapshot, one value in [0, 1] per feature."""
    name = expected_name if expected_name is not None else stored.get("acc_name", "")
    dx = (stored.get("x", 0) + stored.get("w", 0) / 2) - (cand.get("x", 0) + cand.get("w", 0) / 2)
    dy = (stored.get("y", 0) + stored.get("h", 0) / 2) - (cand.get("y", 0) + cand.get("h", 0) / 2)
    a1 = max(1, stored.get("w", 0) * stored.get("h", 0))
    a2 = max(1, cand.get("w", 0) * cand.get("h", 0))
    f = {
        "tag": _eq(stored.get("tag"), cand.get("tag")),
        "id": _eq(stored.get("id"), cand.get("id")) if stored.get("id") else 0.0,
        "name_attr": _eq(stored.get("name_attr"), cand.get("name_attr")) if stored.get("name_attr") else 0.0,
        "classes": _jaccard(stored.get("classes"), cand.get("classes")),
        "type": _eq(stored.get("type"), cand.get("type")),
        "role": _eq(stored.get("role"), cand.get("role")),
        "acc_name": _sim(name, cand.get("acc_name")),
        "text": _sim(stored.get("text"), cand.get("text")),
        "own_text": _sim(stored.get("own_text"), cand.get("own_text")),
        "label": _sim(stored.get("label"), cand.get("label")),
        "placeholder": _sim(stored.get("placeholder"), cand.get("placeholder")),
        "xpath": _xpath_sim(stored.get("xpath"), cand.get("xpath")),
        "location": math.exp(-math.hypot(dx, dy) / 60.0),
        "size": min(a1, a2) / max(a1, a2),
        "neighbor_text": _sim(stored.get("neighbor_text"), cand.get("neighbor_text")),
    }
    return np.array([f[k] for k in FEATURES], dtype=float)


def compatible(action: str, cand: dict) -> bool:
    """Can this action physically apply to this candidate?"""
    tag, typ = cand.get("tag"), (cand.get("type") or "").lower()
    is_text_input = tag == "textarea" or (tag == "input" and typ not in NON_TEXT_TYPES)
    if action in ("fill", "press"):
        return is_text_input
    if action == "select":
        return tag == "select"
    return not (tag in ("select", "textarea") or is_text_input)


class HandWeightMatcher:
    name = "hand"

    def __init__(self, weights: dict | None = None):
        w = weights or HAND_WEIGHTS
        self.w = np.array([w[k] for k in FEATURES], dtype=float)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w / self.w.sum()


class LearnedMatcher:
    name = "learned"

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        self.model.fit(X, y)
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def coefficients(self) -> dict[str, float]:
        return dict(zip(FEATURES, self.model.coef_[0].round(3).tolist()))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @staticmethod
    def load(path) -> "LearnedMatcher":
        with open(path, "rb") as f:
            return LearnedMatcher(pickle.load(f))


def rank(matcher, step, cands: list[dict], slots: dict[str, str]) -> list[tuple[float, dict]]:
    """Score every compatible candidate for a step; best first."""
    from .replayer import fill_slots

    pool = [c for c in cands if compatible(step.action, c)]
    if not pool:
        return []
    expected = None
    if step.name_slot and step.name_slot in slots:
        expected = slots[step.name_slot]
    elif step.locators and step.locators[0]["by"] == "role":
        expected = fill_slots(step.locators[0]["name"], slots)
    X = np.stack([features(step.snapshot, c, expected) for c in pool])
    s = matcher.scores(X)
    order = np.argsort(-s, kind="stable")
    return [(float(s[i]), pool[i]) for i in order]
