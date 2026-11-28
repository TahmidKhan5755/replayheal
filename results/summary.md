# ReplayHeal results

Runs: 861 valid, 34 drift instances rejected by oracle validation.

## Drifted instances

| condition       |   n |   success % | 95% CI    |   silent % |   loud % |   tokens/run |   LLM calls/run |   $ per 1k runs |
|:----------------|----:|------------:|:----------|-----------:|---------:|-------------:|----------------:|----------------:|
| Naive replay    | 263 |        63.1 | 57.1-68.7 |        4.6 |     32.3 |            0 |               0 |               0 |
| T0 hand weights | 263 |        77.2 | 71.7-81.8 |        7.2 |     15.6 |            0 |               0 |               0 |
| T0 learned      | 263 |        77.2 | 71.7-81.8 |        8.4 |     14.4 |            0 |               0 |               0 |

## Silent-failure rate (%) by drift

| row                       |   naive |   t0_hand |   t0_learned |
|:--------------------------|--------:|----------:|-------------:|
| attributes-mild           |     0   |       0   |          0   |
| attributes-severe         |     0   |       0   |          0   |
| natural: login-user-popup |     0   |       0   |          0   |
| natural: multi-layouts    |     0   |       0   |          0   |
| natural: multi-orderings  |     0   |       0   |          0   |
| none                      |     0   |       0   |          0   |
| overlay-mild              |     0   |      12.5 |         12.5 |
| overlay-severe            |     0   |       0   |          0   |
| relabel-mild              |     0   |       0   |          0   |
| relabel-severe            |     0   |      16.7 |         16.7 |
| reorder-mild              |     0   |       0   |          0   |
| reorder-severe            |     0   |       0   |          0   |
| swap-mild                 |    16.7 |      16.7 |         16.7 |
| swap-severe               |    33.3 |      33.3 |         45.8 |
| wrap-mild                 |     0   |       0   |          0   |
| wrap-severe               |     0   |       0   |          0   |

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
