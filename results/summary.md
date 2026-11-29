# ReplayHeal results

Runs: 3157 valid, 34 drift instances rejected by oracle validation.

## Drifted instances

| condition                     |   n |   success % | 95% CI    |   silent % |   loud % |   tokens/run |   LLM calls/run |   $ per 1k runs |
|:------------------------------|----:|------------:|:----------|-----------:|---------:|-------------:|----------------:|----------------:|
| Naive replay                  | 263 |        63.1 | 57.1-68.7 |        4.6 |     32.3 |          0   |            0    |           0     |
| T0 hand weights               | 263 |        77.2 | 71.7-81.8 |        7.2 |     15.6 |          0   |            0    |           0     |
| T0 learned                    | 263 |        77.2 | 71.7-81.8 |        8.4 |     14.4 |          0   |            0    |           0     |
| T0 + T1 (lite)                | 263 |        79.8 | 74.6-84.3 |        8.4 |     11.8 |         49   |            0.15 |           0.019 |
| T0 + T1 (strong)              | 263 |        79.1 | 73.8-83.6 |        8.7 |     12.2 |         68.4 |            0.15 |           0.292 |
| T2 only (no cheap tiers)      | 263 |        90.5 | 86.3-93.5 |        4.6 |      4.9 |        480.2 |            0.7  |           1.831 |
| T0-T2 (no verifier)           | 263 |        89.4 | 85.0-92.5 |        8.4 |      2.3 |        363.3 |            0.53 |           1.374 |
| T0-T2 + verifier              | 263 |        89.4 | 85.0-92.5 |        8.4 |      2.3 |        495.6 |            1.51 |           1.453 |
| T0-T2 + acting verifier       | 263 |        91.3 | 87.2-94.1 |        3.4 |      5.3 |        696.3 |            1.74 |           2.147 |
| T0-T2 + acting verifier (DOM) | 263 |        91.3 | 87.2-94.1 |        1.1 |      7.6 |        808   |            1.83 |           2.538 |
| LLM every run                 | 263 |        89   | 84.6-92.2 |        0   |     11   |       1528.1 |            2.51 |           5.684 |

## Silent-failure rate (%) by drift

| row                       |   naive |   t0_hand |   t0_learned |   t01 |   t01_strong |   t2_only |   t012 |   full |   full_act |   full_act_dom |   llm_every_run |
|:--------------------------|--------:|----------:|-------------:|------:|-------------:|----------:|-------:|-------:|-----------:|---------------:|----------------:|
| attributes-mild           |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| attributes-severe         |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| natural: login-user-popup |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| natural: multi-layouts    |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| natural: multi-orderings  |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| none                      |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| overlay-mild              |     0   |      12.5 |         12.5 |  12.5 |         12.5 |       0   |   12.5 |   12.5 |        0   |            0   |               0 |
| overlay-severe            |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| relabel-mild              |     0   |       0   |          0   |   0   |          4.2 |       0   |    0   |    0   |        0   |            0   |               0 |
| relabel-severe            |     0   |      16.7 |         16.7 |  16.7 |         16.7 |       0   |   16.7 |   16.7 |        0   |            0   |               0 |
| reorder-mild              |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| reorder-severe            |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| swap-mild                 |    16.7 |      16.7 |         16.7 |  16.7 |         16.7 |      16.7 |   16.7 |   16.7 |       16.7 |            4.2 |               0 |
| swap-severe               |    33.3 |      33.3 |         45.8 |  45.8 |         45.8 |      33.3 |   45.8 |   45.8 |       20.8 |            8.3 |               0 |
| wrap-mild                 |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |
| wrap-severe               |     0   |       0   |          0   |   0   |          0   |       0   |    0   |    0   |        0   |            0   |               0 |

## Verifier (before final step) vs. outcome

| approve   |   task failed |   task succeeded |
|:----------|--------------:|-----------------:|
| approved  |            24 |              444 |
| flagged   |            44 |              328 |

## Rejected drift instances

| drift             |   count |
|:------------------|--------:|
| attributes-mild   |       6 |
| attributes-severe |      21 |
| reorder-severe    |       1 |
| wrap-mild         |       3 |
| wrap-severe       |       3 |

## Tier-0 matcher (leave-one-task-out top-1)

hand 70.2% vs learned 85.9% (macro)
