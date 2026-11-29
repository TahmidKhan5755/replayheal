# Repeat after repair

85 runs per policy (17 task/drift pairs, up to 5 visits each).

| policy                          |   runs |   success % | 95% CI    |   silent % |   tokens, 1st visit |   tokens, later visits |   later visits calling an LLM % |   $ per 1k runs |
|:--------------------------------|-------:|------------:|:----------|-----------:|--------------------:|-----------------------:|--------------------------------:|----------------:|
| Static script (forgets repairs) |     85 |        87.1 | 78.3-92.6 |        4.7 |                1750 |                   1640 |                            72.1 |           6.194 |
| Patch repaired locators         |     85 |        88.2 | 79.7-93.5 |        4.7 |                1750 |                   1534 |                            67.6 |           5.939 |
| Patch + recompile from Tier 2   |     85 |        91.8 | 84.0-96.0 |        4.7 |                1750 |                    329 |                            27.9 |           2.208 |

## Tokens on later visits, by drift group

| group          |   patch |   patch_rerecord |   static |
|:---------------|--------:|-----------------:|---------:|
| blocking modal |    3037 |              377 |     3037 |
| natural drift  |     213 |              477 |      784 |
| relabel        |     191 |              191 |      207 |

## By task

|                                         |   patch |   patch_rerecord |   static |
|:----------------------------------------|--------:|-----------------:|---------:|
| ('choose-list', 'overlay-severe')       |    1586 |                0 |     1586 |
| ('choose-list', 'relabel-mild')         |     224 |              224 |      221 |
| ('choose-list', 'relabel-severe')       |     216 |              216 |      219 |
| ('click-button', 'overlay-severe')      |    6760 |             1821 |     6760 |
| ('click-button', 'relabel-mild')        |     396 |              396 |      395 |
| ('click-button', 'relabel-severe')      |     312 |              312 |      311 |
| ('click-collapsible', 'overlay-severe') |    2576 |             1192 |     2576 |
| ('click-collapsible', 'relabel-mild')   |       0 |                0 |        0 |
| ('click-collapsible', 'relabel-severe') |       0 |                0 |       98 |
| ('click-option', 'overlay-severe')      |    3019 |                0 |     3019 |
| ('click-tab', 'overlay-severe')         |    4454 |                0 |     4454 |
| ('enter-password', 'overlay-severe')    |    1574 |                0 |     1574 |
| ('enter-text', 'overlay-severe')        |    2072 |                0 |     2072 |
| ('login-user', 'overlay-severe')        |    2252 |                0 |     2252 |
| ('login-user-popup', 'none')            |     493 |             1284 |      493 |
| ('multi-layouts', 'none')               |     147 |              147 |     1858 |
| ('multi-orderings', 'none')             |       0 |                0 |        0 |
