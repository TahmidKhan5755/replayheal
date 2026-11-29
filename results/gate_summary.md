# Verification gates (all instances: drifted + undrifted)

| policy                                      |   success |   silent |   tokens |   usd_per_1k |   verify_rate |   drifted success |   drifted silent |
|:--------------------------------------------|----------:|---------:|---------:|-------------:|--------------:|------------------:|-----------------:|
| never verify                                |      90.2 |      7.7 |    333   |        1.259 |           0   |              89.4 |              8.4 |
| always verify                               |      92   |      1   |    784.2 |        2.456 |          97.6 |              91.3 |              1.1 |
| oracle gate                                 |      91.6 |      1   |    457.1 |        1.772 |           7.7 |              90.9 |              1.1 |
| rule: id/name mismatch                      |      90.6 |      5.6 |    542.4 |        1.996 |          18.5 |              89.7 |              6.1 |
| rule: a step was repaired                   |      90.6 |      5.2 |    371.6 |        1.38  |           9.8 |              89.7 |              5.7 |
| deviation gate (repair or id/name mismatch) |      90.9 |      3.1 |    581.1 |        2.117 |          28.2 |              90.1 |              3.4 |
| learned gate (held-out task)                |      90.9 |      5.2 |    463.6 |        1.485 |          35.2 |              90.1 |              5.7 |
| learned gate (held-out drift)               |      90.6 |      7   |    442.4 |        1.539 |          20.6 |              89.7 |              7.6 |

```
{
 "n_instances": 287,
 "n_reaching_final_step": 280,
 "n_silent_without_verifier": 22,
 "silent_by_drift": {
  "swap-severe": 11,
  "swap-mild": 4,
  "relabel-severe": 4,
  "overlay-mild": 3
 },
 "coefficients": {
  "n_steps": -0.97,
  "n_healed": -0.51,
  "max_tier": 1.11,
  "any_id_mismatch": 0.45,
  "any_name_mismatch": -0.33,
  "min_label_sim": -0.54,
  "min_acc_sim": 0.85,
  "min_xpath_sim": 1.17,
  "max_shift": -0.12,
  "min_hand_score": -0.09,
  "min_learned_score": -1.0,
  "final_missing": 0.28
 },
 "rule_recall": 0.36363636363636365
}
```