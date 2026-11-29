# TimeWarp Shop: real UI drift

37 tasks compiled on version 1 from GPT-5 traces; replayed on versions 2-6.

| condition                  |   n |   success % | 95% CI    |   silent % |   LLM calls/run |   tokens/run |   $ per 1k runs |
|:---------------------------|----:|------------:|:----------|-----------:|----------------:|-------------:|----------------:|
| Replay + cached answer     | 185 |         4.9 | 2.6-9.0   |        0   |            0    |            0 |            0    |
| Naive replay + reader      | 185 |         2.2 | 0.8-5.4   |        1.6 |            0.05 |           30 |            0.01 |
| T0 hand weights            | 185 |        11.4 | 7.5-16.7  |        6.5 |            0.38 |          596 |            0.16 |
| T0 learned (threshold 0.5) | 185 |         2.2 | 0.8-5.4   |        1.6 |            0.05 |           30 |            0.01 |
| T0 learned (rank only)     | 185 |        20   | 14.9-26.3 |       15.7 |            0.76 |         1375 |            0.36 |
| T0+T1                      | 185 |        20.5 | 15.3-26.9 |       14.1 |            3.37 |         2176 |            0.68 |
| T0+T1+T2                   | 185 |        29.7 | 23.6-36.7 |       14.1 |            5.59 |         5194 |            1.58 |
| T0+T1+T2, escalate on N/A  | 185 |        40.5 | 33.7-47.7 |       14.1 |            7.34 |         7707 |            2.35 |
| LLM every run (Flash-Lite) | 185 |        22.2 | 16.8-28.7 |        0   |           10.43 |        22217 |            6.46 |
| LLM every run (3.5 Flash)  |  13 |         7.7 | 1.4-33.3  |        0   |           14.69 |        52532 |          154.45 |

## Success % by target version

| condition            |   2005 |   2010 |   2015 |   2025 |   classic |
|:---------------------|-------:|-------:|-------:|-------:|----------:|
| answer_cache         |      0 |      0 |      0 |      0 |        24 |
| naive                |      0 |      0 |      0 |      0 |        11 |
| t0_hand              |     11 |     11 |     16 |      8 |        11 |
| t0_learned           |      0 |      0 |      0 |      0 |        11 |
| t0_learned_rank      |     14 |     30 |     16 |     30 |        11 |
| t01                  |      8 |     38 |     19 |     27 |        11 |
| t012                 |     19 |     35 |     27 |     30 |        38 |
| t012_na              |     38 |     51 |     27 |     41 |        46 |
| llm_every_run        |     38 |      5 |     30 |      0 |        38 |
| llm_every_run_strong |    nan |    nan |    nan |      8 |       nan |

## Version 1 (no drift) success %

| condition       |   success |
|:----------------|----------:|
| answer_cache    |        76 |
| llm_every_run   |        25 |
| naive           |        38 |
| t01             |        41 |
| t012            |        49 |
| t012_na         |        54 |
| t0_hand         |        41 |
| t0_learned      |        41 |
| t0_learned_rank |        41 |

## GPT-5 reference (published successful traces only)

|    |   n_successful_traces |   usd_per_run |   steps |   tokens |
|---:|----------------------:|--------------:|--------:|---------:|
|  1 |                    37 |         0.069 |   6.108 |  25741.1 |
|  2 |                    36 |         0.075 |   6.667 |  27181.7 |
|  3 |                    37 |         0.072 |   6.541 |  26814.2 |
|  4 |                    37 |         0.059 |   5.622 |  20997.6 |
|  5 |                    36 |         0.083 |   6.528 |  34681.9 |
|  6 |                    36 |         0.066 |   7.139 |  17392.6 |
