"""Train the learned Tier-0 matcher on drift-labeled pairs, leave-one-task-out.

For each synthetic-drift task T, a logistic regression is trained on pairs from
every other task and evaluated on T (top-1 accuracy over step instances), next
to the hand-weighted baseline. Saves models/matcher_loto.pkl ({task: model,
"__all__": model trained on everything}) and results/matcher_eval.json.
"""
import argparse
import json
import pathlib
import pickle
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from test_pipeline import record  # noqa: E402

from replayheal.drift import Drift, all_drifts  # noqa: E402
from replayheal.matcher import FEATURES, HandWeightMatcher, LearnedMatcher  # noqa: E402
from replayheal.pairs import pairs_for, top1_accuracy  # noqa: E402
from replayheal.tasks import TASKS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()

t0 = time.time()
tasks = [t for t in TASKS if TASKS[t].family == "synthetic"]
data = {}
for t in tasks:
    script = record(t)
    Xs, ys, gs = [], [], []
    for s in range(20, 20 + a.seeds):
        for d in [Drift("none")] + all_drifts(s):
            X, y, g = pairs_for(script, t, s, d)
            if len(y):
                Xs.append(X), ys.append(y), gs.extend(g)
    data[t] = (np.concatenate(Xs), np.concatenate(ys), gs)
    print(f"{t:18s} pairs={len(data[t][1]):5d} steps={len(set(gs)):4d}  ({time.time() - t0:.0f}s)", flush=True)

hand = HandWeightMatcher()
models, per_task = {}, {}
for t in tasks:
    Xtr = np.concatenate([data[o][0] for o in tasks if o != t])
    ytr = np.concatenate([data[o][1] for o in tasks if o != t])
    m = LearnedMatcher().fit(Xtr, ytr)
    models[t] = m.model
    X, y, g = data[t]
    per_task[t] = {"hand": top1_accuracy(hand.scores(X), y, g), "learned": top1_accuracy(m.scores(X), y, g),
                   "n_steps": len(set(g))}
    print(f"{t:18s} hand={per_task[t]['hand']:.3f} learned={per_task[t]['learned']:.3f}", flush=True)

allm = LearnedMatcher().fit(np.concatenate([data[t][0] for t in tasks]), np.concatenate([data[t][1] for t in tasks]))
models["__all__"] = allm.model
macro = {k: float(np.mean([per_task[t][k] for t in tasks])) for k in ("hand", "learned")}
print(f"macro: hand={macro['hand']:.3f} learned={macro['learned']:.3f}")
print("coefficients (all tasks):", allm.coefficients())

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "models" / "matcher_loto.pkl", "wb") as f:
    pickle.dump(models, f)
(ROOT / "results" / "matcher_eval.json").write_text(json.dumps(
    {"per_task": per_task, "macro": macro, "features": FEATURES, "coefficients": allm.coefficients(),
     "train_seeds": list(range(20, 20 + a.seeds))}, indent=1))
