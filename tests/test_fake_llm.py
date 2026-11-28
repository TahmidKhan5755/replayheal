"""Offline smoke test of every code path, using the fake LLM backend.

Run: RH_BACKEND=fake python tests/test_fake_llm.py
"""
import os
import pathlib
import sys
import tempfile

os.environ["RH_BACKEND"] = "fake"
os.environ.setdefault("RH_CACHE_DIR", tempfile.mkdtemp())
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from test_pipeline import record  # noqa: E402

from replayheal.drift import Drift  # noqa: E402
from replayheal.env import Episode  # noqa: E402
from replayheal.healer import Healer  # noqa: E402
from replayheal.llm import make_llm  # noqa: E402
from replayheal.matcher import HandWeightMatcher  # noqa: E402
from replayheal.replayer import Replayer  # noqa: E402
from replayheal.verifier import Verifier  # noqa: E402

cheap, strong = make_llm("cheap"), make_llm("strong")
conds = {
    "naive": lambda: Replayer(),
    "t0_hand": lambda: Replayer(Healer(tiers=(0,), matcher=HandWeightMatcher())),
    "t01": lambda: Replayer(Healer(tiers=(0, 1), repair_llm=cheap)),
    "full": lambda: Replayer(Healer(tiers=(0, 1, 2), repair_llm=cheap, explore_llm=strong), verifier=Verifier(cheap)),
}
cases = [("login-user", Drift("relabel", "severe", 1)), ("click-option", Drift("overlay", "severe", 2)),
         ("choose-list", Drift("swap", "mild", 3))]
for task, drift in cases:
    script = record(task)
    for name, make in conds.items():
        with Episode(task, 301) as ep:
            drift.apply(ep.page)
            r = make().run(script, ep)
        row = r.as_row()
        print(f"{task:14s} {drift.label:16s} {name:8s} {r.outcome:15s} tiers={row['heal_tiers'] or '-':5s} "
              f"calls={r.llm_calls} verifier={row['verifier_approve']}", flush=True)
print("OK", cheap.usage, strong.usage)
