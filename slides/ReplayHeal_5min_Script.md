# ReplayHeal: 5-minute talk script

About 610 words, roughly 4.5–5 minutes at a relaxed pace.

## Slide 1: ReplayHeal
Self-Healing Compiled Web Agents  [0:00–0:15]

Hi, I'm Tahmid. My project is ReplayHeal: a web agent that learns a task once, replays it for free, and repairs itself when the website changes.

## Slide 2: Motivation: smart agents cost too much, cheap scripts break  [0:15–0:50]

Today there are two ways to automate a web task. You can run an LLM agent every time. That's robust, but you pay tokens and seconds on every step. Or you can record a script. That's free and fast, but it breaks as soon as a button is renamed or a popup appears. Worse, it can "succeed" while doing the wrong thing.
Products already cache agent runs as code, but nobody had measured which UI changes break those scripts, which repair is cheapest, or how often replay fails silently. That's what I measured.

## Slide 3: How it works: record once, heal on failure  [0:50–1:45]

ReplayHeal records one LLM run and compiles it into a script. Each step stores several locators, a plain-English intent, and a postcondition, like "this field should now hold the name."
On replay, if a step fails its check, we escalate only as far as needed. Tier 0 uses no LLM: it ranks every element on the page by 15 similarity features. The weights are learned. I get free labels by tagging the true element before injecting drift, which raised matching accuracy from 70 to 86 percent. Tier 1 is one cheap LLM call. Tier 2 hands the rest of the task back to the full agent.
I tested this on 11 MiniWoB tasks with six kinds of injected drift, and on TimeWarp Shop, a real store redesigned over six eras.

## Slide 4: RQ1–2: as good as always-LLM, 4× cheaper  [1:45–2:25]

First result. On 263 drifted pages, naive replay succeeds 63 percent of the time. Tier 0 alone, with zero LLM calls, adds 14 points. With all three tiers we reach 89.4 percent, the same as calling an LLM every run. But only 14 percent of runs ever call an LLM, so it is 4.1 times cheaper.
Relabeled text and popups are what break scripts; layout changes are mostly harmless.

## Slide 5: RQ3–4: silent failures, and when to pay  [2:25–3:05]

But repair has a hidden cost. Once the script repairs itself, silent failures, runs that look fine but did the wrong thing, nearly double, from 4.6 to 8.4 percent. A verifier that can act, and sees field ids, brings that down to 1.1 percent.
Verifying every run is expensive, so when is it worth paying? A simple no-LLM gate, verify only if a step was repaired or an id changed, gets 70 percent of the protection for 55 percent of the cost.

## Slide 6: RQ5: remember what the explorer invented  [3:05–3:40]

Next: what should the agent remember? If the same drifted site comes back, a static script pays to repair it every visit, and patching locators barely helps. But when Tier 2 had to invent a new path, recompiling the script from that run cuts tokens on later visits by 80 percent, and success rises from 87 to 92 percent with no new silent failures.

## Slide 7: RQ6: real redesigns (TimeWarp Shop)  [3:40–4:25]

Finally, real drift. I took published GPT-5 runs on the 2000-era TimeWarp Shop, compiled 37 scripts, and replayed them on five later redesigns: 185 runs per condition.
Naive replay almost never works: 2 percent. Tier 0 gets 20, all three tiers 30. One more free signal, escalating when the reader answers "N/A", reaches 40.5 percent. That beats an LLM agent running from scratch every time, at 22 percent, and is 2.8 times cheaper.

## Slide 8: Takeaways · Questions?  [4:25–5:00]

Three takeaways. Trust the script by default: tiered repair matches an always-LLM agent at a quarter to a third of the cost. Escalate on visible deviation: a repaired step, a changed id, or an "N/A" answer is a free signal to spend more. And remember the explorer's inventions, not small tweaks.
Limitations: the MiniWoB drift is synthetic, TimeWarp has only 37 tasks, and I didn't train a learned escalation policy. Code and results are on GitHub. Thank you, happy to take questions.
