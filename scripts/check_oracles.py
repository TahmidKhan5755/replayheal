"""Sanity check: every task's oracle solves fresh instances (should print N/N)."""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from replayheal.env import Episode  # noqa: E402
from replayheal.tasks import TASKS, resolve_oracle, run_resolved  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--tasks", default="all")
a = p.parse_args()
tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
for name in tasks:
    ok = 0
    for s in range(a.seeds):
        try:
            with Episode(name, 500 + s) as ep:
                run_resolved(ep.page, TASKS[name], resolve_oracle(ep.page, TASKS[name], ep.goal))
                ok += ep.finish() > 0
        except Exception as e:  # noqa: BLE001
            print(f"  {name} seed {500 + s}: {type(e).__name__}: {str(e)[:100]}")
    print(f"{name:20s} {ok}/{a.seeds}", flush=True)
