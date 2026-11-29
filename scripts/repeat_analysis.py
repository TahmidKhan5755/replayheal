"""Summarize the repeat-after-repair experiment (results/repeat_*.csv).

Writes results/repeat_summary.md, results/repeat_eval.json and results/fig_repeat.png.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from replayheal.analysis import GRID, SERIES, SURFACE, _style, wilson  # noqa: E402

ORDER = ["static", "patch", "patch_rerecord"]
LABEL = {"static": "Static script (forgets repairs)", "patch": "Patch repaired locators",
         "patch_rerecord": "Patch + recompile from Tier 2"}
COLOR = {"static": "#9ca3af", "patch": SERIES[2], "patch_rerecord": SERIES[0]}


def group(row):
    if row.drift == "none":
        return "natural drift"
    return "blocking modal" if row.drift == "overlay-severe" else "relabel"


def main():
    df = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("results/repeat_*.csv"))], ignore_index=True)
    df = df.drop_duplicates(["policy", "task", "drift", "run"], keep="last")
    df = df[df.outcome != "invalid"].copy()
    for c in ("tokens", "llm_calls", "dollars"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    key = ["task", "drift", "run"]
    pols = [p for p in ORDER if p in set(df.policy)]
    common = set.intersection(*[set(map(tuple, df[df.policy == p][key].values)) for p in pols])
    df = df[[tuple(r) in common for r in df[key].values]]
    df["group"] = df.apply(group, axis=1)
    df["success"] = (df.outcome == "success").astype(int)
    df["silent"] = (df.outcome == "silent_failure").astype(int)
    df["any_llm"] = (df.llm_calls > 0).astype(int)
    rows = []
    for p in pols:
        g = df[df.policy == p]
        later = g[g.run > 0]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"policy": LABEL[p], "runs": n, "success %": round(100 * k / n, 1),
                     "95% CI": f"{100 * lo:.1f}-{100 * hi:.1f}", "silent %": round(100 * g.silent.mean(), 1),
                     "tokens, 1st visit": round(g[g.run == 0].tokens.mean(), 0),
                     "tokens, later visits": round(later.tokens.mean(), 0),
                     "later visits calling an LLM %": round(100 * later.any_llm.mean(), 1),
                     "$ per 1k runs": round(1000 * g.dollars.mean(), 3)})
    tbl = pd.DataFrame(rows)
    by_group = df[df.run > 0].pivot_table(index="group", columns="policy", values="tokens", aggfunc="mean").round(0)
    by_task = df[df.run > 0].pivot_table(index=["task", "drift"], columns="policy", values="tokens",
                                         aggfunc="mean").round(0)
    md = ["# Repeat after repair", "", f"{len(common)} runs per policy "
          f"({df.groupby(['task', 'drift']).ngroups} task/drift pairs, up to 5 visits each).", "",
          tbl.to_markdown(index=False), "", "## Tokens on later visits, by drift group", "", by_group.to_markdown(), "",
          "## By task", "", by_task.to_markdown(), ""]
    (ROOT / "results/repeat_summary.md").write_text("\n".join(md))
    (ROOT / "results/repeat_eval.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(3.6, 2.6), facecolor=SURFACE)
    for p in pols:
        g = df[df.policy == p].groupby("run").tokens.mean()
        ax.plot(g.index + 1, g.values, "-o", ms=4, lw=2, color=COLOR[p], label=LABEL[p],
                markeredgecolor=SURFACE, markeredgewidth=1)
    ax.set_xlabel("Visit to the same drifted site", fontsize=8)
    ax.set_ylabel("LLM tokens per run", fontsize=8)
    ax.set_xticks(sorted(df.run.unique() + 1))
    ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_repeat.png", dpi=250, facecolor=SURFACE)


if __name__ == "__main__":
    main()
