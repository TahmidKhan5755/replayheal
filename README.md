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
export RH_CHEAP_MODEL=gemini-2.5-flash-lite   # repair + verifier
export RH_STRONG_MODEL=gemini-2.5-flash       # explorer
```

Any OpenAI-compatible endpoint also works: `RH_BACKEND=openai OPENAI_BASE_URL=... OPENAI_API_KEY=...`.
LLM responses are cached in `.llm_cache/`, so reruns are free.

## Run

```bash
python scripts/train_matcher.py --seeds 3                      # learned Tier 0 (no LLM, ~4 min)
python -m replayheal record --explorer scripted --force        # compile oracle runs -> artifacts/scripts
python -m replayheal replay --seeds 3 --conditions naive,t0_hand,t0_learned        # no LLM (~35 min)
python -m replayheal record --explorer llm --out-dir artifacts/scripts_llm         # LLM explores each task once
python -m replayheal replay --seeds 3 --conditions t01,full,llm_every_run          # uses LLM
python -m replayheal analyze                                   # tables + figures in results/
```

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
