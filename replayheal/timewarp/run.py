"""Real-drift experiment on TimeWarp Shop.

1. ``compile``: re-execute the published GPT-5 trajectory for each task on UI version 1 through
   our Recorder, check it still earns reward 1, and compile it into a script.
2. ``replay``: replay every script on UI versions 1-6 under each condition.

Conditions (Tier 1 and the reader use the cheap model; Tier 2 and LLM-every-run use RH_TW_EXPLORER):
  answer_cache   replay navigation, then repeat the recorded answer verbatim (upper bound of caching)
  naive          first locator only; cheap reader answers from the replayed pages
  t0_hand        + Tier 0 with hand weights
  t0_learned     + Tier 0 with the matcher learned on MiniWoB++ (transfer to a different site), threshold 0.5
  t0_learned_rank  same matcher, top-ranked candidate taken regardless of score
  t01            + Tier 1
  t012           + Tier 2 (the explorer finishes the task, including the answer)
  t012_na        t012, and a reader answer of "N/A" (pages lack the answer) also hands over to Tier 2
  llm_every_run  no script: the explorer answers from scratch

Usage:
  python -m replayheal.timewarp.run compile
  python -m replayheal.timewarp.run replay --conditions naive,t0_learned --out results/tw_runs.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pathlib
import pickle
import time

from ..explorer import explore
from ..healer import Healer
from ..llm import make_llm, LLM
from ..matcher import HandWeightMatcher, LearnedMatcher
from ..replayer import Replayer
from ..runner import load_matchers
from ..script import Recorder, Script, compile_script
from .env import TWEpisode, ensure_servers
from .reader import make_reader

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACES = ROOT / "third_party" / "tw_traces"
SCRIPTS = ROOT / "artifacts" / "tw_scripts"
FIELDS = ["condition", "task", "version", "reward", "outcome", "tokens", "llm_calls", "dollars", "seconds",
          "max_tier", "n_healed", "n_failed", "first_fail_reason", "heal_tiers", "answer"]


# ----------------------------------------------------------------------------- traces
class _Stub:
    """Stand-in for AgentLab/BrowserGym classes when unpickling published traces."""

    def __init__(self, *a, **k):
        self.__dict__["_args"] = a

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:
            state = {**(state[0] or {}), **(state[1] or {})}
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __call__(self, *a, **k):
        return _Stub(*a)

    # pickled dict/list subclasses restore their items through these
    def __setitem__(self, k, v):
        self.__dict__.setdefault("_items", {})[k] = v

    def append(self, v):
        self.__dict__.setdefault("_list", []).append(v)

    def extend(self, vs):
        self.__dict__.setdefault("_list", []).extend(vs)


class _Unpickler(pickle.Unpickler):
    """Load published AgentLab step files without installing AgentLab: unknown classes become stubs."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:  # noqa: BLE001
            return type(name, (_Stub,), {})


def trace_actions(run_dir: pathlib.Path) -> list[str]:
    acts = []
    k = 0
    while (run_dir / f"step_{k}.pkl.gz").exists():
        with gzip.open(run_dir / f"step_{k}.pkl.gz") as f:
            step = _Unpickler(f).load()
        a = getattr(step, "action", None)
        if a:
            acts.append(a)
        k += 1
    return acts


def download_trace(version: str, run: str, n_steps: int) -> pathlib.Path:
    import urllib.request

    d = TRACES / version / run
    d.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/datasets/sparklabutah/TimeWarp-GPT5-Traces/resolve/main/"
    for k in range(n_steps + 1):
        f = d / f"step_{k}.pkl.gz"
        if not f.exists():
            try:
                urllib.request.urlretrieve(base + urllib.request.quote(f"{version}/{run}/step_{k}.pkl.gz"), f)
            except Exception:  # noqa: BLE001
                break
    return d


def cmd_compile(a):
    runs = json.loads((TRACES / "shop_runs.json").read_text())["version_1"]
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    ensure_servers([1])
    log = []
    for tid, run in runs:
        out = SCRIPTS / f"{tid}.json"
        if out.exists() and not a.force:
            continue
        info = json.loads((TRACES / "version_1" / run / "summary_info.json").read_text())
        d = download_trace("version_1", run, info["n_steps"])
        acts = trace_actions(d)
        with TWEpisode(tid, 1) as ep:
            rec = Recorder(ep)
            for act in acts:
                if ep.reward is not None:
                    break
                rec.act(act)
            reward = ep.finish()
            ok = reward > 0 and any(x.kind == "answer" for x in rec.actions)
            if ok:
                s = compile_script(f"tw{tid}", 1, ep.goal, rec.actions, explorer="gpt-5 (TimeWarp trace)")
                out.write_text(s.to_json())
        log.append({"task": tid, "trace_actions": acts, "reward": reward, "compiled": ok,
                    "steps": len(rec.actions)})
        print(f"task {tid}: {len(acts)} trace actions -> reward {reward} {'compiled' if ok else 'SKIP'}", flush=True)
    (ROOT / "artifacts" / "tw_compile_log.json").write_text(json.dumps(log, indent=1))


# ----------------------------------------------------------------------------- replay
def condition(cond, cheap: LLM, explorer: LLM, model):
    reader = make_reader(cheap)
    if cond == "answer_cache":
        return Replayer(reader=None)
    if cond == "naive":
        return Replayer(reader=reader)
    if cond == "t0_hand":
        return Replayer(Healer(tiers=(0,), matcher=HandWeightMatcher()), reader=reader)
    if cond == "t0_learned":
        return Replayer(Healer(tiers=(0,), matcher=LearnedMatcher(model), threshold=0.5), reader=reader)
    if cond == "t0_learned_rank":  # learned ranking, no score threshold (the postcondition still guards each step)
        return Replayer(Healer(tiers=(0,), matcher=LearnedMatcher(model), threshold=0.0), reader=reader)
    if cond == "t01":
        return Replayer(Healer(tiers=(0, 1), matcher=LearnedMatcher(model), threshold=0.5, repair_llm=cheap),
                        reader=reader)
    if cond == "t012":
        return Replayer(Healer(tiers=(0, 1, 2), matcher=LearnedMatcher(model), threshold=0.5, repair_llm=cheap,
                               explore_llm=explorer, explore_steps=10), reader=reader)
    if cond == "t012_na":
        return Replayer(Healer(tiers=(0, 1, 2), matcher=LearnedMatcher(model), threshold=0.5, repair_llm=cheap,
                               explore_llm=explorer, explore_steps=10), reader=reader, escalate_on_na=True)
    raise ValueError(cond)


def cmd_replay(a):
    import os

    cheap = make_llm("cheap")
    explorer = LLM(model=os.environ.get("RH_TW_EXPLORER", cheap.model), backend=cheap.backend)
    model = load_matchers(ROOT / "models" / "matcher_loto.pkl")["__all__"]  # trained on MiniWoB++ only
    versions = [int(v) for v in a.versions.split(",")]
    ensure_servers(versions)
    out = ROOT / a.out
    done = set()
    if out.exists():
        with open(out) as f:
            done = {(r["condition"], r["task"], r["version"]) for r in csv.DictReader(f)}
    new = not out.exists()
    scripts = sorted(SCRIPTS.glob("*.json"), key=lambda p: int(p.stem))
    if a.tasks:
        keep = set(a.tasks.split(","))
        scripts = [p for p in scripts if p.stem in keep]
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for p in scripts:
            script = Script.from_json(p.read_text())
            tid = int(p.stem)
            for v in versions:
                for cond in a.conditions.split(","):
                    if (cond, str(tid), str(v)) in done:
                        continue
                    t0 = time.time()
                    with TWEpisode(tid, v) as ep:
                        if cond == "llm_every_run":
                            r = explore(ep, explorer, max_steps=15)
                            row = {"reward": r.reward, "outcome": "success" if r.success else "loud_failure",
                                   "tokens": r.usage.tokens, "llm_calls": r.usage.calls, "dollars": r.usage.dollars,
                                   "max_tier": -1}
                        else:
                            row = condition(cond, cheap, explorer, model).run(script, ep).as_row()
                        row["answer"] = (ep.answer or "")[:200]
                    row.update(condition=cond, task=tid, version=v, seconds=round(time.time() - t0, 1))
                    w.writerow(row)
                    f.flush()
                    print(f"{cond:13s} task {tid:3d} v{v} {row['outcome']:15s} tok={row['tokens']}", flush=True)
    print("cheap", cheap.usage, "explorer", explorer.usage)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--force", action="store_true")
    c.set_defaults(fn=cmd_compile)
    r = sub.add_parser("replay")
    r.add_argument("--conditions", default="answer_cache,naive,t0_hand,t0_learned,t01,t012")
    r.add_argument("--versions", default="1,2,3,4,5,6")
    r.add_argument("--tasks", default="")
    r.add_argument("--out", default="results/tw_runs.csv")
    r.set_defaults(fn=cmd_replay)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
