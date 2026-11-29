# ReplayHeal

**A web agent that learns a task once, replays it for free, and repairs itself when the website changes.**

LLM web agents are robust but call a model on every click. Replaying a recorded run
as a script is free, but breaks when the page changes, and sometimes "succeeds"
while clicking the wrong thing. ReplayHeal compiles a successful LLM run into a
Playwright script and, when a step breaks, escalates through three repair tiers of
increasing cost:

| Tier | What it does | LLM calls |
|---|---|---|
| 0 | Relocate the element by multi-attribute matching (hand-set **or learned** weights) | 0 |
| 1 | One LLM call picks the element among Tier 0's top-k, given the step's intent | 1 |
| 2 | The ReAct explorer takes over from the broken step | several |

A pre-commit **verifier** checks the page before the final, irreversible action to
catch silent failures.

The study measures, under controlled UI drift on BrowserGym / MiniWoB++:
* **RQ1 fragility:** which kinds of drift break compiled scripts, and how often;
* **RQ2 healing value:** success vs. LLM cost for each repair tier;
* **RQ3 silent failures:** how often a replay finishes but does the wrong thing, and whether a verifier catches it.

## Results

263 drifted page instances per condition (12 synthetic drifts on 8 tasks + 3 naturally drifting tasks, 3 unseen seeds).
Full table: [`results/summary.md`](results/summary.md); write-up: [`report/main.pdf`](report/main.pdf).

| Policy | Success | Silent failures | LLM tokens / run | $ / 1k runs |
|---|---|---|---|---|
| Naive replay (first locator) | 63.1% | 4.6% | 0 | 0 |
| Tier 0, learned matcher | 77.2% | 8.4% | 0 | 0 |
| Tiers 0+1 | 79.8% | 8.4% | 49 | 0.02 |
| Tier 2 only (no cheap tiers) | 90.5% | 4.6% | 480 | 1.83 |
| **Tiers 0-2** | **89.4%** | 8.4% | **363** | **1.37** |
| **Tiers 0-2 + acting verifier with field ids** | **91.3%** | **1.1%** | 808 | 2.54 |
| LLM on every run (no script) | 89.0% | 0% | 1,528 | 5.68 |

* The cascade matches an LLM agent that solves every run from scratch at **4.1x lower cost**, calling an LLM on only 14% of runs.
* Tier 0 alone adds 14 points with no LLM; the learned matcher reaches 85.9% held-out top-1 accuracy vs. 70.2% for hand weights.
* An acting verifier that sees field ids cuts silent failures from 8.4% to 1.1%.
* Scripts recorded by the LLM itself replay just like oracle-recorded ones (62.4% / 76.8% / 92.0%).
* **When to verify (RQ4):** a free check of what changed since recording ("did a step need repair, or does an acted element's id/name differ?") verifies 28% of runs and keeps ~70% of the verifier's protection at ~55% of its cost; a gate learned from 22 silent failures does not generalize to held-out tasks or drift types. See `results/gate_summary.md`.
* **What to remember (RQ5):** recompiling the explorer's Tier-2 fix into the script cuts LLM tokens on later visits to the same changed site by 80% (1,640 -> 329); patching locators alone barely helps. See `results/repeat_summary.md`.

![success by drift](results/fig_fragility.png)

### Real UI drift: TimeWarp Shop

Scripts compiled from TimeWarp's published GPT-5 runs on its 2000-era shop, replayed on the
2005 / 2010 / 2015 / 2025 / classic redesigns (37 tasks x 5 versions = 185 runs per condition;
Flash-Lite for every LLM role). Full table: [`results/tw_summary.md`](results/tw_summary.md).

| Policy | Success | Silent | Tokens/run | $ / 1k runs |
|---|---|---|---|---|
| Naive replay + reader | 2.2% | 1.6% | 30 | 0.01 |
| Tier 0, learned matcher (rank only; trained on MiniWoB++) | 20.0% | 15.7% | 1,375 | 0.36 |
| Tiers 0-2 | 29.7% | 14.1% | 5,194 | 1.58 |
| **Tiers 0-2, escalate when the reader answers "N/A"** | **40.5%** | 14.1% | 7,707 | 2.35 |
| LLM on every run (same model and harness) | 22.2% | 0% | 22,217 | 6.46 |

The learned matcher's scores are miscalibrated on the new site but its ranking transfers; the reader's
"N/A" is a free signal to escalate.

Setup (one-off): clone `sparklabutah/timewarp` into `third_party/timewarp`, download the shop data from
its Hugging Face dataset, build the Lucene index (`env/webshop/search_engine`), and download the GPT-5
traces into `third_party/tw_traces`. Then:

```bash
python -m replayheal.timewarp.run compile                    # re-execute GPT-5 traces on version 1 and compile
python -m replayheal.timewarp.run replay --out results/tw_runs_a.csv
python scripts/tw_analysis.py
```

## How it works

```
explorer (ReAct LLM) ──► recorder ──► compiler ──► script (locators, slots, intent, postconditions)
                                                        │
              drifted page ◄── drift generator          ▼
                    │                             replayer ── step fails ──► healer T0 → T1 → T2
                    └──────────────────────────────────────────────────────► verifier ──► reward
```

* **Compiler** (`replayheal/script.py`): BrowserGym's per-step element ids become durable
  locators (role+name, label, text, id, xpath). Typed values and goal-named targets become
  parameter slots, so a script replays on new task instances.
* **Drift generator** (`replayheal/drift.py`): 6 kinds × 2 severities — relabel, attributes,
  reorder, wrap, overlay, swap — plus MiniWoB's built-in layout variants, ordering shuffles, and popups.
  A drift instance is kept only if an oracle, acting on the *same DOM nodes*, still solves the task.
* **Learned matcher** (`replayheal/matcher.py`, `scripts/train_matcher.py`): the drift generator
  knows which new element replaced each old one, so it labels training pairs for free. A logistic
  regression is trained leave-one-task-out and compared with Similo-style hand weights.

## Setup

Python 3.11 or 3.12.

```bash
bash scripts/setup.sh                 # pip deps, Chromium, MiniWoB++ (pinned commit)
python scripts/check_oracles.py       # every task should print N/N
```

LLM access (free tier works): get a key at [Google AI Studio](https://aistudio.google.com) and

```bash
export GEMINI_API_KEY=...             # never commit this
export RH_CHEAP_MODEL=gemini-3.1-flash-lite   # repair + verifier (default)
export RH_STRONG_MODEL=gemini-3.5-flash       # explorer (default)
export RH_BUDGET_USD=5                        # optional hard cap on list-price spend per command
```

Any OpenAI-compatible endpoint also works: `RH_BACKEND=openai OPENAI_BASE_URL=... OPENAI_API_KEY=...`.
LLM responses are cached in `.llm_cache/`, so reruns are free.

## Run

```bash
python scripts/train_matcher.py --seeds 3                      # learned Tier 0 (no LLM, ~4 min)
python -m replayheal record --explorer scripted --force        # compile oracle runs -> artifacts/scripts
python -m replayheal replay --seeds 3 --conditions naive,t0_hand,t0_learned        # no LLM (~35 min)
python -m replayheal record --explorer llm --out-dir artifacts/scripts_llm         # LLM explores each task once
python -m replayheal replay --seeds 3 --conditions t01 --out results/runs.csv     # uses LLM from here on
python -m replayheal replay --seeds 3 --conditions full,full_act --out results/runs_full.csv
python -m replayheal replay --seeds 3 --conditions full_act_dom --out results/runs_dom.csv
python -m replayheal replay --seeds 3 --conditions t012 --out results/runs_t012.csv
python -m replayheal replay --seeds 3 --conditions t2_only,t01_strong --out results/runs_abl.csv
python -m replayheal replay --seeds 3 --conditions llm_every_run --llm-every-run-seeds 3 --out results/runs_every.csv
python -m replayheal replay --seeds 3 --conditions naive,t0_learned,full_act \
    --scripts-dir artifacts/scripts_llm --out results/runs_llmscripts.csv          # the LLM's own scripts
python -m replayheal analyze                                   # merges the runs_*.csv files
python -m replayheal replay --seeds 3 --conditions t012_probe --out results/runs_probe.csv
python scripts/gate_analysis.py                                # RQ4: when to verify
python -m replayheal.repeat --runs 5                           # RQ5: repeat visits after a repair
python scripts/repeat_analysis.py
```

Conditions are documented at the top of `replayheal/runner.py`.

All replay conditions use the same compiled scripts (`artifacts/scripts`), so they differ only in
how they repair; `artifacts/scripts_llm` measures how well and how cheaply the LLM explorer records.
`replay` appends to `results/runs.csv` and skips rows already there, so an interrupted run
(for example, a free-tier quota error) resumes where it stopped.

No API key? `RH_BACKEND=fake python tests/test_fake_llm.py` exercises every code path offline.

## Tasks

| Task | Drift source |
|---|---|
| login-user, enter-text, enter-password, click-button, click-option, choose-list, click-tab, click-collapsible | synthetic (6 kinds × 2 severities) |
| login-user-popup | natural: random interrupting popup |
| multi-layouts | natural: 5 different page layouts |
| multi-orderings | natural: shuffled field order |

## Layout

```
replayheal/   env, tasks (oracles), script (record/compile), replayer, drift, matcher,
              pairs (labels), healer, explorer, verifier, llm, runner, analysis
scripts/      setup, check_oracles, check_drifts, test_pipeline, train_matcher
results/      runs.csv, summary.md, figures
artifacts/    compiled scripts, exploration logs
```

## Related work

Web test repair (WATER, VISTA, Similo), record/replay breakage studies (Hammoudi et al., ICST 2016),
agent memory (Agent Workflow Memory, SkillWeaver, plan caching), agent record-and-replay (AgentRR),
and industry caching (Skyvern, Stagehand, browser-use workflow-use). See the report for citations.

Course project for CS 496 Agent AI, Northwestern University, Fall 2026.
