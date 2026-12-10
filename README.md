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

None of this has been run. The public log found this rule close to chance on its small label set, so treat it as a study of the method, not a competitive entry. Attribution is in [NOTICE.md](NOTICE.md).

## Sources

- [Official challenge starter kit](https://github.com/aimo-interp/getting-started)
- [Participant methods, logs, and reports](https://github.com/minjuyang56/aimo-interp-log)

See [implementation details](docs/implementation.md) for inputs and limitations.
