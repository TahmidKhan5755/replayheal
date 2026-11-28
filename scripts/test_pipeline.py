"""No-LLM pipeline test: record each task with the scripted oracle, compile, replay on new seeds.

Every task should replay successfully on undrifted instances.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from replayheal.env import Episode  # noqa: E402
from replayheal.replayer import Replayer  # noqa: E402
from replayheal.runner import _scripted_record  # noqa: E402
from replayheal.tasks import TASKS  # noqa: E402


def record(name):
    script, reward = _scripted_record(name)
    assert reward > 0, f"recording failed for {name}"
    return script


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--tasks", default="all")
    a = p.parse_args()
    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    for name in tasks:
        script = record(name)
        outs = []
        for s in range(200, 200 + a.seeds):
            with Episode(name, s) as ep:
                outs.append(Replayer().run(script, ep).outcome)
        ok = sum(o == "success" for o in outs)
        print(f"{name:20s} steps={len(script.steps)} replay {ok}/{len(outs)}  regex={script.goal_regex[:50]}",
              flush=True)
        if ok < len(outs):
            print("   ", outs)
