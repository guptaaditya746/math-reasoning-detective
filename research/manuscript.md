# Robust mathematical answers — working manuscript

## Abstract

Semantic changes can alter a correct solution. A useful robustness label must distinguish rewordings from changes that require a new answer. We propose a paired study of regularised hidden-state probe against length and topic features. The primary question is whether the change improves balanced accuracy on unseen groups.

## Methods

Fit and select layers inside grouped folds and keep all versions together. Check the entire time budget. The proposed search varies regularisation strength over 0.01, 0.1, 1. We select the best mean development gain, resolving ties by the listed order. Each independent problem source contributes equally to the exploratory estimate.

Average sensitivity and specificity per source containing both classes. Preserve the existing AUC and problem-level permutation test as primary.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| balanced accuracy | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Searching layers before splitting inflates apparent performance. Repeat feature selection inside the original null procedure. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[GSM-SEM](https://arxiv.org/abs/2605.07053)
