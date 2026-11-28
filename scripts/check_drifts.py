"""Per drift: how many instances pass oracle validation, and does naive replay survive?"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from test_pipeline import record  # noqa: E402

from replayheal.drift import all_drifts, validate  # noqa: E402
from replayheal.env import Episode  # noqa: E402
from replayheal.replayer import Replayer  # noqa: E402
from replayheal.tasks import TASKS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--tasks", default="all")
a = p.parse_args()
tasks = [t for t in (TASKS if a.tasks == "all" else a.tasks.split(",")) if TASKS[t].family == "synthetic"]
for name in tasks:
    script = record(name)
    for s in range(300, 300 + a.seeds):
        cells = []
        for d in all_drifts(s):
            with Episode(name, s) as ep:
                valid = validate(ep, TASKS[name], d)
            if not valid:
                cells.append(f"{d.label}:INV")
                continue
            with Episode(name, s) as ep:
                d.apply(ep.page)
                o = Replayer().run(script, ep).outcome
            cells.append(f"{d.label}:{o[0].upper()}")
        print(f"{name:18s} {s} " + " ".join(cells), flush=True)
