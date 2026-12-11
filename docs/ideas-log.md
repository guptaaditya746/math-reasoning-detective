# Ideas log (AIMO Interpretability)

Nothing here has run on a real model yet; the overnight smoke run is the first attempt.

## Tried: worked
(none yet)

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| H22 answer-agreement rule | Near chance in the public participant log | Agreement across perturbations is not a reliable robustness signal on the small public sample. |

## To try
- Hidden-state probes (last prompt token, several layers), as in the official baselines.
- Token-uncertainty profile features, as in the starter kit.
- Cheap forward-pass features first; truncated generation only if time allows
  (the whole run is capped at 3600 s).
- Read the workshop reports after the awards (Dec 12) and copy the *ideas*, with credit.
- Audit any feature for label leakage (an old `permutation_type` column leaked labels).
