# Ideas log (AIMO Interpretability)

Nothing here has run on a real model yet; the overnight smoke run is the first attempt.

## Tried: worked
(none yet)

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Generation-based `are_robust` (sample answers, apply H22) on Qwen3.5-4B, H100 | Fast run (600 s budget): real score on 0/8 problems. Full run (2400 s budget, 4+2 samples, 4096 tokens): real score on 1/8. Output was `True` for all 8 both times. | Reasoning chains are far too long to finish inside the budget, so nearly every problem falls back to the neutral `True`. The real run must cover the whole hidden set in 3600 s, so generation cannot work. The adapter currently predicts a constant. |
| Idea | Result | Why |
| --- | --- | --- |
| H22 answer-agreement rule | Near chance in the public participant log | Agreement across perturbations is not a reliable robustness signal on the small public sample. |

## To try
- **Next step (decided from the run above):** replace generation with one forward pass per
  prompt and a probe trained on `train-main-v2` (see research notes). Time it on the
  smoke problems first; the budget is whole-run.
- Hidden-state probes (last prompt token, several layers), as in the official baselines.
- Token-uncertainty profile features, as in the starter kit.
- Cheap forward-pass features first; truncated generation only if time allows
  (the whole run is capped at 3600 s).
- Read the workshop reports after the awards (Dec 12) and copy the *ideas*, with credit.
- Audit any feature for label leakage (an old `permutation_type` column leaked labels).

## Research notes (checked 2026-12-11)
- **A labelled training set now exists:** `aimo-interp/train-main-v2` (verified): 94 rows over
  36 problems, 59 robust / 21 non-robust / 14 unlabelled, licence `other`. Labels follow a
  public rule: robust iff `max_drop <= 0.10`, non-robust iff `>= 0.25`; 0.11-0.21 is left null.
  The row count changed over time (82 -> 94), so pin the revision.
- Idea: regress `max_drop` first, then threshold, instead of fitting a binary label to 80 rows.
- Idea: reasoning effort as an explicit feature (gpt-oss has low/medium/high).
- Idea: one forward pass per prompt (final-token hidden states, entropy) instead of
  generation; the 3600 s cap covers the whole run.
- Reported by an outside audit, not checked by us: a public paper, arXiv:2611.38628
  ("Easy to Solve, Hard to Break?"), predicts robustness from probes trained on unlabelled problems.
- Licence is `other`: fine to use locally; do not commit the data into the public repo.

## Working rules (decided 2026-12-11)
- These repos are for private learning, so licences do not block *local* experiments:
  third-party adapters, datasets and published methods may be used on the user's machine.
- Attribution is still kept for anything reused.
- The repos are public, so third-party code, weights and data are **not committed**; scripts
  download them at run time. Results built on borrowed or contaminated parts are labelled
  as learning experiments, never as leaderboard-style numbers.
