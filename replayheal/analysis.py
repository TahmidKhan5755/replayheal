"""Tables and figures from results/runs.csv.

Outputs (in results/):
  summary.md          main table (success / silent / loud with 95% Wilson CIs, tokens, $),
                      silent-failure pivot, verifier confusion matrix
  fig_fragility.png   success rate by drift type x condition (heatmap)
  fig_frontier.png    success vs. LLM tokens per run (cost frontier)
  fig_outcomes.png    outcome mix per drift type for the most capable condition
  fig_matcher.png     Tier-0 top-1 accuracy per held-out task, hand vs. learned
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
SERIES = ["#2a78d6", "#e8743b", "#1a9e77", "#8f5cc2", "#c9a227", "#d6457a"]
BLUE_RAMP = ["#f1f6fd", "#cfe0f7", "#9fc2ef", "#6aa0e4", "#2a78d6", "#1d5aa6", "#123d72"]
OUTCOME_COLORS = {"success": "#1a9e77", "silent_failure": "#d6457a", "loud_failure": "#9ca3af"}

COND_ORDER = ["naive", "t0_hand", "t0_learned", "t01", "t01_strong", "t2_only", "t012", "full", "full_act", "full_act_dom", "llm_every_run"]
COND_LABEL = {
    "naive": "Naive replay", "t0_hand": "T0 hand weights", "t0_learned": "T0 learned",
    "t01": "T0 + T1 (lite)", "t01_strong": "T0 + T1 (strong)", "t2_only": "T2 only (no cheap tiers)", "t012": "T0-T2 (no verifier)",
    "full": "T0-T2 + verifier", "full_act": "T0-T2 + acting verifier", "full_act_dom": "T0-T2 + acting verifier (DOM)", "llm_every_run": "LLM every run",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)


def load(paths):
    """Load one or more runs CSVs (a path, or a list of paths); invalid-instance rows are deduplicated."""
    paths = [paths] if isinstance(paths, (str, pathlib.Path)) else list(paths)
    df = pd.concat([pd.read_csv(p) for p in paths if pathlib.Path(p).exists()], ignore_index=True)
    df = df.drop_duplicates(subset=["condition", "task", "seed", "drift"], keep="last")
    invalid = df[df.condition == "invalid"]
    df = df[df.condition != "invalid"].copy()
    df["success"] = (df.outcome == "success").astype(int)
    df["silent"] = (df.outcome == "silent_failure").astype(int)
    df["loud"] = (df.outcome == "loud_failure").astype(int)
    for c in ("tokens", "llm_calls", "dollars"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df, invalid


def _conds(df):
    return [c for c in COND_ORDER if c in set(df.condition)]


def main_table(df) -> pd.DataFrame:
    """Drifted instances only (synthetic drift != none, plus natural-drift tasks)."""
    d = df[(df.drift != "none") | (df.family == "natural")]
    rows = []
    for c in _conds(d):
        g = d[d.condition == c]
        n, k = len(g), int(g.success.sum())
        lo, hi = wilson(k, n)
        rows.append({
            "condition": COND_LABEL[c], "n": n, "success %": round(100 * k / n, 1),
            "95% CI": f"{100 * lo:.1f}-{100 * hi:.1f}",
            "silent %": round(100 * g.silent.mean(), 1), "loud %": round(100 * g.loud.mean(), 1),
            "tokens/run": round(g.tokens.mean(), 1), "LLM calls/run": round(g.llm_calls.mean(), 2),
            "$ per 1k runs": round(1000 * g.dollars.mean(), 3),
        })
    return pd.DataFrame(rows)


def _drift_rows(df):
    d = df.copy()
    d["row"] = np.where(d.family == "natural", "natural: " + d.task, d.drift)
    order = ["none"] + sorted(x for x in d.row.unique() if x != "none" and not x.startswith("natural")) + \
            sorted(x for x in d.row.unique() if x.startswith("natural"))
    return d, order


HEAT_CONDS = ["naive", "t0_learned", "t01", "t012", "full_act_dom", "llm_every_run"]


def fig_fragility(df, out):
    """Heatmap: drift conditions across, repair conditions down (wide, fits a page-width figure)."""
    d, order = _drift_rows(df)
    conds = [c for c in HEAT_CONDS if c in set(d.condition)]
    M = np.full((len(conds), len(order)), np.nan)
    for j, r in enumerate(order):
        for i, c in enumerate(conds):
            g = d[(d.row == r) & (d.condition == c)]
            if len(g):
                M[i, j] = 100 * g.success.mean()
    counts = [len(d[(d.row == r) & (d.condition == conds[0])]) for r in order]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(7.6, 0.24 * len(conds) + 1.35), facecolor=SURFACE)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(order)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 60 else INK)
    labels = [f"{r.replace('natural: ', 'nat: ')} ({n})" for r, n in zip(order, counts)]
    ax.set_xticks(range(len(order)), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(conds)), [COND_LABEL[c] for c in conds])
    _style(ax)
    ax.tick_params(length=0, labelsize=7.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    plt.close(fig)


SHORT = {
    "naive": "Naive replay", "t0_hand": "T0 hand", "t0_learned": "T0 (learned)", "t01": "T0+T1 lite",
    "t01_strong": "T0+T1 strong", "t2_only": "T2 only", "t012": "T0+T1+T2", "full": "Full (logging verifier)",
    "full_act": "Full, acting verifier", "full_act_dom": "Full, acting verifier + DOM", "llm_every_run": "LLM every run",
}
ACCENT = {"full_act_dom": SERIES[0], "llm_every_run": SERIES[1]}


def fig_frontier(df, out):
    """Cost vs. success as a forest plot: one row per condition, ordered by LLM tokens per run."""
    d = df[(df.drift != "none") | (df.family == "natural")]
    rows = []
    for c in _conds(d):
        if c == "t0_hand":
            continue  # identical success to the learned matcher; shown in the table
        g = d[d.condition == c]
        n, s = len(g), int(g.success.sum())
        lo, hi = wilson(s, n)
        rows.append((c, g.tokens.mean(), 100 * s / n, 100 * lo, 100 * hi, 1000 * g.dollars.mean()))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(4.8, 0.22 * len(rows) + 0.7), facecolor=SURFACE)
    for i, (c, tok, y, lo, hi, usd) in enumerate(rows):
        col = ACCENT.get(c, "#9ca3af")
        ax.plot([lo, hi], [i, i], color=col, lw=2.2, solid_capstyle="round")
        ax.plot([y], [i], "o", ms=6, color=col, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.text(101.5, i, f"{tok:,.0f}", va="center", ha="right", fontsize=6.5, color=INK if c in ACCENT else MUTED,
                transform=ax.transData)
    ax.text(101.5, len(rows) - 0.35, "tokens/run", va="bottom", ha="right", fontsize=6.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [SHORT[r[0]] for r in rows])
    for lab, r in zip(ax.get_yticklabels(), rows):
        lab.set_color(INK if r[0] in ACCENT else MUTED)
    ax.set_xlim(55, 102)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xticks([60, 70, 80, 90])
    ax.set_xlabel("Success on drifted pages (%, 95% CI)", fontsize=8)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    plt.close(fig)


def fig_outcomes(df, out):
    conds = _conds(df)
    best = next((c for c in ("full_act_dom", "full_act", "full", "t01", "t0_learned", "t0_hand", "naive") if c in conds), conds[-1])
    d, order = _drift_rows(df[df.condition == best])
    order = [r for r in order if r in set(d.row)]
    fig, ax = plt.subplots(figsize=(5.6, 0.28 * len(order) + 1.2), facecolor=SURFACE)
    left = np.zeros(len(order))
    for oc in ("success", "silent_failure", "loud_failure"):
        vals = np.array([100 * (d[d.row == r].outcome == oc).mean() for r in order])
        ax.barh(range(len(order)), vals, left=left, color=OUTCOME_COLORS[oc], edgecolor=SURFACE, linewidth=2,
                height=0.7, label=oc.replace("_", " "))
        left += vals
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of runs")
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(f"Outcomes: {COND_LABEL[best]}", fontsize=10, color=INK, loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_matcher(eval_json, out):
    p = pathlib.Path(eval_json)
    if not p.exists():
        return None
    ev = json.loads(p.read_text())
    tasks = list(ev["per_task"])
    hand = [100 * ev["per_task"][t]["hand"] for t in tasks]
    learned = [100 * ev["per_task"][t]["learned"] for t in tasks]
    y = np.arange(len(tasks))
    fig, ax = plt.subplots(figsize=(3.6, 0.24 * len(tasks) + 0.9), facecolor=SURFACE)
    ax.barh(y - 0.19, hand, height=0.36, color=SERIES[1], label="hand weights", edgecolor=SURFACE, linewidth=1)
    ax.barh(y + 0.19, learned, height=0.36, color=SERIES[0], label="learned (held-out task)", edgecolor=SURFACE,
            linewidth=1)
    ax.set_yticks(y, tasks)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tier-0 top-1 accuracy (%)")
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return ev


def analyze(runs_csv, out_dir, prefix: str = ""):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, invalid = load(runs_csv)
    tbl = main_table(df)
    fig_fragility(df, out_dir / "fig_fragility.png")
    fig_frontier(df, out_dir / "fig_frontier.png")
    fig_outcomes(df, out_dir / "fig_outcomes.png")
    ev = fig_matcher(out_dir / "matcher_eval.json", out_dir / "fig_matcher.png")

    d, _ = _drift_rows(df)
    silent = d.pivot_table(index="row", columns="condition", values="silent", aggfunc="mean")
    silent = (100 * silent[[c for c in COND_ORDER if c in silent.columns]]).round(1)

    lines = ["# ReplayHeal results", "",
             f"Runs: {len(df)} valid, {len(invalid)} drift instances rejected by oracle validation.", "",
             "## Drifted instances", "", tbl.to_markdown(index=False), "",
             "## Silent-failure rate (%) by drift", "", silent.to_markdown(), ""]
    if "verifier_approve" in df and df.verifier_approve.notna().any():
        v = df[df.verifier_approve.notna()].copy()
        v["approve"] = v.verifier_approve.astype(str).str.lower().isin(["true", "1"])
        cm = pd.crosstab(v.approve.map({True: "approved", False: "flagged"}),
                         v.success.map({1: "task succeeded", 0: "task failed"}))
        lines += ["## Verifier (before final step) vs. outcome", "", cm.to_markdown(), ""]
    if not invalid.empty:
        lines += ["## Rejected drift instances", "",
                  invalid.groupby("drift").size().rename("count").to_frame().to_markdown(), ""]
    if ev:
        lines += ["## Tier-0 matcher (leave-one-task-out top-1)", "",
                  f"hand {100 * ev['macro']['hand']:.1f}% vs learned {100 * ev['macro']['learned']:.1f}% (macro)", ""]
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
