"""When should the agent pay for verification?  Offline evaluation of verification gates.

Every test instance was replayed twice under identical conditions:
  * t012_probe    Tiers 0-2, no verifier, plus the no-LLM consistency probe (features)
  * full_act_dom  Tiers 0-2 + acting DOM-aware verifier
Up to the final step the two runs are identical (same scripts, same cached LLM replies), so
for any gate g(x) we can read off what would have happened: verify -> the full_act_dom row,
skip -> the t012_probe row. This is an exact counterfactual for the decision before the final step.

Gates compared: never verify, always verify, an oracle (verify only runs that would fail
silently), a hand rule (verify if any acted element's id/name differs from the recording),
and a logistic-regression gate on the probe features, evaluated leave-one-task-out and
leave-one-drift-type-out (no instance's own task / drift type is in its training set).

Writes results/gate_eval.json, results/gate_summary.md and results/fig_gate.png.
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from replayheal.analysis import GRID, INK, MUTED, SERIES, SURFACE, _style, wilson  # noqa: E402
from replayheal.probe import PROBE_FEATURES  # noqa: E402

KEY = ["task", "seed", "drift"]


def load():
    p = pd.read_csv(ROOT / "results/runs_probe.csv")
    d = pd.read_csv(ROOT / "results/runs_dom.csv")
    p = p[p.condition == "t012_probe"].drop_duplicates(KEY, keep="last").set_index(KEY)
    d = d[d.condition == "full_act_dom"].drop_duplicates(KEY, keep="last").set_index(KEY)
    p, d = p.align(d, join="inner", axis=0)
    df = pd.DataFrame(index=p.index)
    df["family"] = p.family
    df["drift_kind"] = p.drift_kind.fillna("none")
    df["drifted"] = (p.index.get_level_values("drift") != "none") | (p.family == "natural")
    for tag, src in (("skip", p), ("ver", d)):
        df[f"{tag}_outcome"] = src.outcome
        df[f"{tag}_tokens"] = pd.to_numeric(src.tokens, errors="coerce").fillna(0)
        df[f"{tag}_usd"] = pd.to_numeric(src.dollars, errors="coerce").fillna(0)
    feats = p.features.fillna("").map(lambda s: json.loads(s) if isinstance(s, str) and s.startswith("{") else None)
    df["has_feat"] = feats.notna()
    for k in PROBE_FEATURES:
        df[k] = feats.map(lambda f, k=k: f[k] if f else np.nan)
    df["y"] = (df.skip_outcome == "silent_failure").astype(int)
    return df.reset_index()


def evaluate(df, verify: np.ndarray, name: str):
    verify = verify & df.has_feat.values  # the gate can only act when the run reaches the final step
    out = np.where(verify, df.ver_outcome, df.skip_outcome)
    tok = np.where(verify, df.ver_tokens, df.skip_tokens)
    usd = np.where(verify, df.ver_usd, df.skip_usd)
    res = {"policy": name, "n": int(len(df))}
    for scope, m in (("all", np.ones(len(df), bool)), ("drifted", df.drifted.values)):
        o = out[m]
        k = int((o == "success").sum())
        lo, hi = wilson(k, len(o))
        res[scope] = {"success": round(100 * k / len(o), 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)],
                      "silent": round(100 * (o == "silent_failure").mean(), 1),
                      "tokens": round(float(tok[m].mean()), 1), "usd_per_1k": round(1000 * float(usd[m].mean()), 3),
                      "verify_rate": round(100 * float(verify[m].mean()), 1)}
    return res


def loo_scores(df, group_col):
    s = np.full(len(df), np.nan)
    X_all = df[PROBE_FEATURES].fillna(0).values
    for g in df[group_col].unique():
        test = (df[group_col] == g).values & df.has_feat.values
        train = (df[group_col] != g).values & df.has_feat.values
        if not test.any():
            continue
        if df.y[train].nunique() < 2:
            s[test] = 0.0
            continue
        sc = StandardScaler().fit(X_all[train])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5)
        clf.fit(sc.transform(X_all[train]), df.y[train])
        s[test] = clf.predict_proba(sc.transform(X_all[test]))[:, 1]
    return s


def main():
    df = load()
    rows = [
        evaluate(df, np.zeros(len(df), bool), "never verify"),
        evaluate(df, np.ones(len(df), bool), "always verify"),
        evaluate(df, df.y.values.astype(bool), "oracle gate"),
        evaluate(df, ((df.any_id_mismatch > 0) | (df.any_name_mismatch > 0)).values, "rule: id/name mismatch"),
        evaluate(df, ((df.n_healed > 0) | (df.max_tier >= 0)).values, "rule: a step was repaired"),
        # "deviation gate": verify iff the run deviated from its recording (formulated after inspecting the probe data)
        evaluate(df, ((df.any_id_mismatch > 0) | (df.any_name_mismatch > 0) | (df.n_healed > 0) | (df.max_tier >= 0)).values,
                 "deviation gate (repair or id/name mismatch)"),
    ]
    curves = {}
    for group in ("task", "drift_kind"):
        s = loo_scores(df, group)
        df[f"score_{group}"] = s
        rows.append(evaluate(df, s >= 0.5, f"learned gate (held-out {group.replace('_kind', '')})"))
        curves[group] = [evaluate(df, s >= t, f"t={t:.2f}") for t in np.linspace(0.02, 0.98, 49)]
    # full-data coefficients, for interpretation
    m = df.has_feat.values
    sc = StandardScaler().fit(df.loc[m, PROBE_FEATURES].fillna(0))
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5).fit(
        sc.transform(df.loc[m, PROBE_FEATURES].fillna(0)), df.y[m])
    coefs = dict(zip(PROBE_FEATURES, clf.coef_[0].round(2).tolist()))
    pos = df[df.y == 1]
    info = {"n_instances": int(len(df)), "n_reaching_final_step": int(df.has_feat.sum()),
            "n_silent_without_verifier": int(df.y.sum()),
            "silent_by_drift": pos.drift.value_counts().to_dict(), "coefficients": coefs,
            "rule_recall": float(((pos.any_id_mismatch > 0) | (pos.any_name_mismatch > 0)).mean()) if len(pos) else None}
    (ROOT / "results/gate_eval.json").write_text(json.dumps({"policies": rows, "curves": curves, "info": info},
                                                            indent=1, default=str))

    tbl = pd.DataFrame([{"policy": r["policy"], **{f"{k}": v for k, v in r["all"].items() if k != "ci"},
                         "drifted success": r["drifted"]["success"], "drifted silent": r["drifted"]["silent"]}
                        for r in rows])
    md = ["# Verification gates (all instances: drifted + undrifted)", "", tbl.to_markdown(index=False), "",
          "```", json.dumps(info, indent=1, default=str), "```"]
    (ROOT / "results/gate_summary.md").write_text("\n".join(md))
    print("\n".join(md))

    # figure: silent-failure rate vs tokens/run (all instances)
    fig, ax = plt.subplots(figsize=(4.4, 2.9), facecolor=SURFACE)
    c = curves["drift_kind"]
    ax.plot([r["all"]["tokens"] for r in c], [r["all"]["silent"] for r in c], color=SERIES[0], lw=2,
            label="learned gate (held-out drift type)", zorder=2)
    c = curves["task"]
    ax.plot([r["all"]["tokens"] for r in c], [r["all"]["silent"] for r in c], color=SERIES[0], lw=1.2, ls="--",
            label="learned gate (held-out task)", zorder=2)
    marks = {"never verify": "#9ca3af", "always verify": SERIES[1], "oracle gate": INK,
             "deviation gate (repair or id/name mismatch)": SERIES[2]}
    for r in rows:
        if r["policy"] in marks:
            ax.plot([r["all"]["tokens"]], [r["all"]["silent"]], "o", ms=7, color=marks[r["policy"]],
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
            ax.annotate(r["policy"], (r["all"]["tokens"], r["all"]["silent"]), xytext=(6, 4),
                        textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.set_xlabel("LLM tokens per run", fontsize=8)
    ax.set_ylabel("Silent failures (% of runs)", fontsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_gate.png", dpi=250, facecolor=SURFACE)


if __name__ == "__main__":
    main()
