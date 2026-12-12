# Math Reasoning Detective

## The problem

When an AI gets a maths problem right, did it use a reliable method, or did it depend on a fragile clue? A correct final answer alone does not tell us.

The AIMO Interpretability Challenge asks participants to predict whether a model answers a particular problem robustly. A robust model keeps performing when the problem is changed in ways that preserve the essential reasoning.

## Example

Imagine an AI solves a word problem about apples. If the names or wording change while the maths stays the same, does the model still solve it? A detective system estimates whether its answer holds up across those variants.

## Method

The project implements a documented answer-agreement rule from the public [AIMO participant experiment log](https://github.com/minjuyang56/aimo-interp-log). It samples the original problem and answer-preserving variants, uses the original answers' majority as a pseudo-gold, and checks whether variant majorities change. It is a proxy for robustness, not measured correctness.

The participant repository reports mostly negative findings on its small public label set. This implementation does not claim a leaderboard result or reproduce the team's full experiments.

## What is included

- The H22 scoring rule, with unfinished samples excluded (not counted wrong) and a "no score" result when evidence is too thin.
- Independent rule-based rewrites (rename symbols, typos, irrelevant sentence) and a model-rephrase helper guarded by a number-preservation check. The `domain` and `expert` families are not implemented.
- An `are_robust(model_id, reasoning_effort, problems)` entry point matching the official interface, plus a ZIP builder (`submission/`). It uses only the standard library, PyTorch and Transformers, as the offline evaluation runtime requires. Because the rules allow 3600 seconds for the whole prediction run, it splits a time budget across problems, draws several samples per batched call, and treats samples cut off by the deadline as unfinished (so they are excluded, not counted wrong).

The public log found this rule close to chance on its small label set; our own runs could not score it in time (see Results). Attribution is in [NOTICE.md](NOTICE.md).

## Study conclusion

**Closed (12 Dec 2026).** Negative result: no forward-pass probe beat its calibrated permutation null on 80 public labels (headline p = 0.144), and two CPU follow-ups on public labels also failed their pre-registered rules. The run-3 reasoning-length probe is built and tested but was never executed.

![Study conclusion: four panels of measured results](https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/docs/figures/study_conclusion.png)

Full write-up, including what run 3 was expected to show (expectations, not measurements): [STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).

## Results: forward-pass robustness probe (run 20261211-201417, 1× H100 NVL)

**Hypothesis.** Robustness to rephrasing is readable from a single forward pass over the problem text, without sampling.

**Setup.** `aimo-interp/train-main-v2`: 80 labelled rows, 36 problems, 74% robust (robust iff max_drop ≤ 0.10, non-robust iff ≥ 0.25). Reader: Qwen3.5-4B (32 layers); exploratory readers: Skywork-OR1-Math-7B, Olmo-3-7B-Think, DeepSeek-R1-0528-Qwen3-8B. Probe: ridge (dual form, nested λ) or logistic, cross-validated with folds grouped by problem. Inference: problem-level permutation null (features shuffled across problems), cluster bootstrap CIs. Headline and decision rule (p < 0.05) fixed before the run.

| Feature set | AUC | 95% CI | null mean | p |
| --- | --- | --- | --- | --- |
| **HEADLINE: reader L16 + model/effort one-hot** | 0.641 | [0.42, 0.84] | 0.47 | 0.144 |
| reader L16 + meta → regress max_drop | 0.691 | [0.49, 0.86] | 0.44 | 0.050 |
| reader scalars (surprisal, entropy, …) + meta | 0.637 | [0.41, 0.86] | 0.42 | 0.070 |
| reader L8 / L16 / L24 / L32 alone | 0.57 / 0.65 / 0.48 / 0.60 | — | 0.48 | 0.15–0.49 |
| meta only (model × effort) | 0.322 | [0.23, 0.44] | 0.44 | 0.856 |

![Left: AUC by relative layer depth for four reader models against the permutation-null band. Right: AUC with 95% CI and null 95th percentile for nine pre-specified feature sets](docs/figures/probe_layers.png)

- **Negative result.** The headline fails its pre-registered test (p = 0.144). Best secondary set: p = 0.050, which does not survive 9 comparisons.
- **The exploratory peak is noise-compatible.** Olmo-3-7B-Think reaches AUC 0.80 at about 12% depth, but the best of 36 layers on *random* features already reaches 0.72–0.80 in our calibration tests.
- **The null matters.** Base-rate features sit at AUC 0.32, not 0.5 (small grouped CV biases pooled out-of-fold AUC downward), and a row-level label shuffle is anti-conservative (p = 0.02 on random features). Only the problem-level permutation null is calibrated (≤ 1/6 seeds below 0.05).
- **Cost is not the constraint.** 0.07–0.16 s per prompt, 73–136 s model load: more than 20,000 prompts fit in the 3,600 s budget. The limiting factor is 80 labels.

Generation-based baseline (H22 answer agreement): 0–1 of 8 problems finish inside the time budget, so it returns a constant "robust". It is not usable as an entry.

**Reproduce.** [`scripts/extract_features.py`](scripts/extract_features.py) → [`scripts/run_probe.py`](scripts/run_probe.py); statistics in [`src/math_reasoning_detective/probe.py`](src/math_reasoning_detective/probe.py). Full report and logs: [physics-through-ai-eyes `runs/20261211-201417/math/`](https://github.com/guptaaditya746/physics-through-ai-eyes/tree/main/runs/20261211-201417/math). Learning experiment on public labels; not a competition score.

## Sources

- [Official challenge starter kit](https://github.com/aimo-interp/getting-started)
- [Participant methods, logs, and reports](https://github.com/minjuyang56/aimo-interp-log)

See [implementation details](docs/implementation.md) for inputs and limitations.
