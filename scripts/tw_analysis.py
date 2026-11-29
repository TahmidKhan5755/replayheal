"""Summarize the TimeWarp real-drift experiment (results/tw_runs_*.csv).

Writes results/tw_summary.md, results/tw_eval.json and results/fig_tw.png.
Scripts were compiled on UI version 1 (2000-era theme); versions 2-6 are the drifted targets.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from replayheal.analysis import BLUE_RAMP, INK, SURFACE, _style, wilson  # noqa: E402

ORDER = ["answer_cache", "naive", "t0_hand", "t0_learned", "t0_learned_rank", "t01", "t012", "t012_na",
         "llm_every_run", "llm_every_run_strong"]
LABEL = {"answer_cache": "Replay + cached answer", "naive": "Naive replay + reader", "t0_hand": "T0 hand weights",
         "t0_learned": "T0 learned (threshold 0.5)", "t0_learned_rank": "T0 learned (rank only)",
         "t01": "T0+T1", "t012": "T0+T1+T2", "t012_na": "T0+T1+T2, escalate on N/A", "llm_every_run": "LLM every run (Flash-Lite)",
         "llm_every_run_strong": "LLM every run (3.5 Flash)"}
VERSION = {1: "2000 (recorded)", 2: "2005", 3: "2010", 4: "2015", 5: "2025", 6: "classic"}


def load():
    frames = []
    for p in sorted(ROOT.glob("results/tw_runs_*.csv")):
        if p.stat().st_size == 0:
            continue
        d = pd.read_csv(p, keep_default_na=False)  # keep literal "N/A" answers
        if p.stem.endswith("_strong"):
            d["condition"] = d.condition.replace({"llm_every_run": "llm_every_run_strong"})
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["condition", "task", "version"], keep="last")
    for c in ("tokens", "llm_calls", "dollars", "version", "task"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["version"] = df.version.astype(int)
    # an explicit "N/A" answer means the agent reported that it could not answer: a loud, not silent, failure
    na = df.answer.astype(str).str.strip().str.upper().str.startswith("N/A")
    df.loc[(df.outcome == "silent_failure") & na, "outcome"] = "loud_failure"
    df["success"] = (df.outcome == "success").astype(int)
    df["silent"] = (df.outcome == "silent_failure").astype(int)
    return df


def gpt5_reference():
    runs = json.loads((ROOT / "third_party/tw_traces/shop_runs.json").read_text())
    out = {}
    for v in range(1, 7):
        rs = []
        for _, r in runs.get(f"version_{v}", []):
            p = ROOT / "third_party/tw_traces" / f"version_{v}" / r / "summary_info.json"
            if p.exists():
                rs.append(json.loads(p.read_text()))
        if rs:
            out[v] = {"n_successful_traces": len(rs), "usd_per_run": float(np.mean([x["stats.cum_cost"] for x in rs])),
                      "steps": float(np.mean([x["n_steps"] for x in rs])),
                      "tokens": float(np.mean([x["stats.cum_input_tokens"] + x["stats.cum_output_tokens"] for x in rs]))}
    return out


def main():
    df = load()
    drift = df[df.version > 1]
    conds = [c for c in ORDER if c in set(drift.condition)]
    rows = []
    for c in conds:
        g = drift[drift.condition == c]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"condition": LABEL[c], "key": c, "n": n, "success %": round(100 * k / n, 1),
                     "95% CI": f"{100 * lo:.1f}-{100 * hi:.1f}", "silent %": round(100 * g.silent.mean(), 1),
                     "LLM calls/run": round(g.llm_calls.mean(), 2), "tokens/run": round(g.tokens.mean(), 0),
                     "$ per 1k runs": round(1000 * g.dollars.mean(), 2)})
    tbl = pd.DataFrame(rows)
    by_v = drift.pivot_table(index="condition", columns="version", values="success", aggfunc="mean").mul(100).round(0)
    by_v = by_v.reindex([c for c in ORDER if c in by_v.index])
    v1 = df[df.version == 1].groupby("condition").success.mean().mul(100).round(0)
    ref = gpt5_reference()
    md = ["# TimeWarp Shop: real UI drift", "",
          f"{drift.task.nunique()} tasks compiled on version 1 from GPT-5 traces; replayed on versions 2-6.", "",
          tbl.drop(columns="key").to_markdown(index=False), "", "## Success % by target version", "",
          by_v.rename(columns=VERSION).to_markdown(), "", "## Version 1 (no drift) success %", "",
          v1.to_markdown(), "", "## GPT-5 reference (published successful traces only)", "",
          pd.DataFrame(ref).T.round(3).to_markdown(), ""]
    (ROOT / "results/tw_summary.md").write_text("\n".join(md))
    (ROOT / "results/tw_eval.json").write_text(json.dumps({"table": rows, "by_version": by_v.to_dict(),
                                                           "gpt5": ref}, indent=1, default=str))
    print("\n".join(md))

    heat = by_v.loc[[c for c in by_v.index if c != "t0_learned"]]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(4.6, 0.26 * len(heat) + 0.9), facecolor=SURFACE)
    ax.imshow(heat.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7, color="white" if val > 60 else INK)
    ax.set_xticks(range(heat.shape[1]), [VERSION[v] for v in heat.columns])
    ax.set_yticks(range(heat.shape[0]), [LABEL[c] for c in heat.index])
    _style(ax)
    ax.tick_params(length=0, labelsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Shop UI version (script recorded on 2000)", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_tw.png", dpi=250, facecolor=SURFACE)


if __name__ == "__main__":
    main()
