# Robust mathematical answers

**Does a probe detect robust solutions beyond surface cues?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Semantic changes can alter a correct solution. A useful robustness label must distinguish rewordings from changes that require a new answer. [Read the reference](https://arxiv.org/abs/2605.07053)

Start with [the existing project entry point](../scripts/run_probe.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | length and topic features |
| Candidate | regularised hidden-state probe |
| Outcome | balanced accuracy (higher is better) |
| Independent unit | independent problem source |
| Development grid | regularisation strength · 0.01, 0.1, 1 |

Fit and select layers inside grouped folds and keep all versions together. Check the entire time budget.

**Source fields.** source, problem family, transformation, label, prediction and elapsed time. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Average sensitivity and specificity per source containing both classes. Preserve the existing AUC and problem-level permutation test as primary.

**What could produce a misleading win?** Searching layers before splitting inflates apparent performance. Repeat feature selection inside the original null procedure.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
