# Ideas log (AIMO Interpretability)

## To try

Optional follow-ups to [the probe study](../NOTES.md). The earlier AUC of 0.641 did not clear the shuffled-problem test. Keep related versions of a problem in one split and plan sample size before collecting labels.

### 1. Can a better label separate robustness from lucky agreement?

Build families with verified paraphrases, symbol changes and a minimal numerical edit that changes the answer. Have independent reviewers check equivalence and solutions. Measure correctness, stability and sensitivity separately. Test the existing agreement rule against constant, random and genuinely solving controls.

**Decision.** On unseen problem families require fewer false passes for shortcut controls at matched solver recall. Report reviewer disagreement and how often the new label changes the original verdict.

### 2. Do hidden states add information beyond surface cues?

Collect a larger labelled set with independent problem sources. Compare length and topic features, a fixed-layer probe and a regularised multi-layer probe. Choose layers and penalties only inside grouped training folds. Repeat all selection inside each problem-level permutation.

**Decision.** Require a positive paired AUC difference over surface features on unseen sources and a corrected permutation p below 0.05. Plot learning curves and record whole-run inference time against the 3,600-second limit.

### 3. Can cheap probes decide when extra reasoning is worth the time?

Train a router on out-of-fold predictions to send uncertain cases to a bounded second pass. Compare with one pass, random routing and fixed extra computation on every item. Include decoding, timeouts and fallback predictions in the timing replay.

**Decision.** Freeze thresholds before a full unseen batch. Require higher AUC than both single-pass and equal-cost random routing within 3,600 seconds. Report coverage, timeout rate and performance by problem difficulty.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Earlier study

The entries below follow the original timeline. Later results supersede earlier plans.

Run `20261211-201417` (1× H100 NVL) is the only executed GPU run. The study is closed; see the end of this log.

## Tried: worked
(none yet)

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Generation-based `are_robust` (sample answers, apply H22) on Qwen3.5-4B, H100 | Fast run (600 s budget): real score on 0/8 problems. Full run (2400 s budget, 4+2 samples, 4096 tokens): real score on 1/8. Output was `True` for all 8 both times. | Reasoning chains are far too long to finish inside the budget, so nearly every problem falls back to the neutral `True`. The real run must cover the whole hidden set in 3600 s, so generation cannot work. The adapter currently predicts a constant. |
| Idea | Result | Why |
| --- | --- | --- |
| H22 answer-agreement rule | Near chance in the public participant log | Agreement across perturbations is not a reliable robustness signal on the small public sample. |

## Built 2026-12-11 (CPU-tested only)
- `scripts/extract_features.py`: one forward pass per problem, final prompt token at every layer,
  plus prompt surprisal / final entropy; records seconds per prompt against the 3600 s cap.
- `scripts/run_probe.py` + `probe.py`: grouped-by-problem CV (6 folds x 5 repeats), nested ridge
  penalty, cluster bootstrap, permutation nulls. Two views: READER (one model describes every
  problem; covers all 80 labelled rows incl. gpt-oss) and SELF (the row's own model; 43 rows).

## Lessons from testing the probe on random features (before any real run)
| Observation | Why | What we do instead |
| --- | --- | --- |
| One-hot model_id x effort alone gives AUC **0.32** on the real labels (0.09 on the 43 self rows), interval below 0.5. | Pooled out-of-fold AUC with tiny per-model counts: holding out a robust row lowers that model's training rate, so scores anti-correlate with labels. Its own permutation null averages 0.44. | Never read "distance from 0.5" alone; compare each set with its own null. |
| Row-level label shuffling made random hidden states look significant (p = 0.02). | Labels are correlated within a problem; shuffling rows destroys that and makes the null too narrow. | Null for per-problem features: give each problem ANOTHER problem's feature vector, keep labels and metadata. Calibration test: 6 random seeds, at most 1 with p < 0.05. |
| Picking the best of 36 layers on RANDOM features gives AUC 0.72-0.80 per model. | Maximum over many noisy curves. | The per-layer plot is labelled exploratory; only the pre-registered middle layer is tested. |
| Random 2560-d hidden states: headline AUC 0.57, null mean 0.37, p = 0.055. | Same pooling bias, in the null too. | A real result must beat the null, e.g. p < 0.05 (pre-registered). |

## Earlier proposals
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

## Run 20261211-201417 (2026-12-12, H100 NVL)

| Idea | Outcome | Why / next |
| --- | --- | --- |
| HEADLINE: Qwen3.5-4B L16 + meta, ridge, grouped CV | Did not work: AUC 0.641, p = 0.144 | 80 labels; the signal, if any, is below detection |
| Regress max_drop instead of the binary label | Borderline: AUC 0.691, p = 0.050 | Not significant after 9 tests. To try: pre-register max_drop regression as the next headline |
| Reader scalars (surprisal, entropy) | p = 0.070 | Cheap; keep as a baseline |
| Per-layer scan, 4 readers | Peak 0.80 (Olmo, early layer) | Within the best-of-36 range on random features (0.72–0.80): not evidence |
| Forward-pass cost | 0.07–0.16 s/prompt | Fits the 3,600 s budget easily; compute is not the problem, labels are |
| Next | — | More labels (generate our own robustness labels with variants), or a pooled multi-model probe |

## Open question (2026-12-12)

The train-main-v2 dataset card reports 82 rows / 71 labelled; our pinned revision (fa8af758) had 94 / 80. Before the next official test, record which revision and row set it uses. Research note: `docs/research/2026-12-12-aimo-robustness.md`.

## Built for run 3 (2026-12-12, CPU-tested only)
- `scripts/generate_lengths.py`: one capped sample per problem (T 1.0, top-k 40, top-p 0.95, the organisers' label settings); records reasoning length, natural termination and (for MATH) correctness. Ran end to end on a tiny random model on CPU.
- `scripts/prepare_math.py`: 300 seeded MATH level-5 problems, official problems removed.
- `scripts/length_probe.py`: ridge on the mid-layer prompt state → log reasoning length, trained on MATH only (no robustness labels). ONE pre-registered test on the official rows: within-model permutation (problems shuffled inside each model), 10,000 reps, success needs p < 0.05 AND beating every no-fit control; AUC < 0.5 is a failure (sign flip). Controls: problem length, generated length on the official problem, not finishing under the cap.
- Lesson from testing: never break ties by row order in a control (it injects order as signal); a constant control must score 0.5.
- Synthetic checks: a planted length signal is found (AUC 0.87, p 0.002); three no-signal worlds are not called a success.

## Refinement R4 • 2026-12-12 • implemented, fixtures only

No-fit signals, tested against shorter prompt text within model and effort.
Each fails if AUC ≤ 0.5 or the paired 98.33% problem bootstrap lower endpoint
for AUC gain is ≤ 0. Transductive scores condition on the fixed prompt corpus.

- `math_turn` tests whether consistent directions of consecutive middle-layer Qwen residual updates indicate stable computation.
- `math_density` tests whether Qwen middle-layer representations close to the other prompts by mean cosine indicate familiar problems.
- `math_consensus` tests whether low dispersion of final-entropy percentile ranks across four readers signals robust problems.

No real AIMO result yet. Next use independent reference prompts to remove dependence on the evaluation corpus.

## R5 • 2026-12-12 • CPU fixtures only

Repaired turn, density and consensus. All six stratified probes now shuffle
problem scores 10,000 times within model while keeping efforts together. Fail
for raw p ≥ .005 (10-slot Bonferroni including M3 and three controls), robust
AUC ≤ .5, a tie/loss against any matched no-fit control, or a nonpositive
98.33% lower bound vs shorter text. Missing Qwen control coverage is inconclusive.

- `math_efficiency` predicts that a direct quarter-to-three-quarter residual
  path signals robustness. Unlike turn, this measures the full path.
- `math_neighbours` predicts that retaining cosine neighbours across depth
  signals stable representation. Five neighbours fixed in advance.
- `math_termination` predicts that a midpoint ridge trained on MATH completion
  transfers to AIMO. This predicts the censoring event, not token count.

The controls include reader length and natural completion, plus matched own
model controls when present. R6 should check independent perturbations.

## R6 • 2026-12-12 • label-structure tests, CPU only

The CPU dry run of the cluster driver (physics-through-ai-eyes `cluster/dry_run.sh`, tiny random
Qwen2 in place of each reader) found two integration bugs here, both fixed: `length_probe.py`
crashed (NumPy shape error) when every MATH generation of a model hit the cap, which would have
killed M3 for all models; `math_termination` raised instead of reporting inconclusive.

Two new tests, own Bonferroni family of 12 slots (raw p < .00417; R5 rules unchanged):

- `math_shared`: fragility is a property of the problem. Score each labelled row by the mean
  max_drop of OTHER models on the same problem; must beat shorter text and pass a within-model
  permutation test. A pass sets a ceiling-like reference for any problem-only probe; a failure
  says robustness labels are mostly model-specific (or noise).
- `math_effort`: more test-time compute buys robustness. gpt-oss medium vs high effort on the
  same problems, exact sign-flip test; fewer than ten paired problems is inconclusive.


## Study closed (2026-12-12)

The study ends here. Run `20261211-201417` is the only executed GPU run; run 3 was built, unit-tested,
dry-run on CPU and smoke-tested on a Kaggle T4, but never executed, because no GPU allocation was
available. Its pre-registered rules stay in `cluster/NEXT_RUN_PLAN.md` (physics repo) as a ready
protocol. What each run-3 experiment was expected to show, with the basis for each expectation, is in
[STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).
Those are expectations, not results. No result in this repo was produced without running it.

## Repository clean-up (2026-12-28, CPU, no new study result)

- Result files copied into `results/`, so every number in the README traces to this repo.
- `scripts/null_calibration.py` repeats the row-shuffle check on 300 made-up noise studies: 10.7% false
  alarms for shuffled rows, 5.3% for shuffled problems. The older single value (p = 0.02) was never saved as a file.
- Correction: the exploratory peak of 0.80 is the best of Olmo's 32 layers (128 layers over four readers), not of 36.
- Fixed: `rename_symbols` could rename a symbol in one formula and not in another; `score_problem` crashed on an
  unfinished sample in the short form; `are_robust` ignored effort "high"; `kedro run` needed `conf/local`.
  None of them touches a reported result: the probe uses none of this code.
