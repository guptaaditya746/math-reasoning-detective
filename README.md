# Can hidden states predict robustness to rephrasing?

Independent evaluation study. An inexpensive probe would be useful for routing uncertain problems to a second pass. On 80 labels the evidence is too weak to choose a routing threshold.

**Reproduce the selection pressure.** Keep all variants of one problem in the same fold. Fit the probe on training groups and score held-out problems. Shuffle at the problem level and repeat the same layer search inside each permutation. Comparing the winning layer to one randomly selected layer understates the number of chances to win. Treat the single-layer peak as an exploratory lead.

From the repository root, run `python -m pytest -q tests/test_core.py` with the project installed and pytest available. These CPU checks exercise the scoring logic. See the runs below for experiment requirements.

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

<p align="center"><i>Can one forward pass tell whether a model's maths answer survives rephrasing?</i></p>


<p align="center"><img src="docs/figures/probe_layers.png" alt="Probe AUC by layer depth for four models, and tested feature sets against their permutation nulls" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** We could not show that it can. A hidden-state probe on 80 public labels reached AUC 0.641, but
about 1 in 7 shuffled runs does as well (p = 0.144; the rule fixed in advance was p < 0.05). The best single layer looks strong
(AUC 0.80), but on random numbers the best of many layers looks strong too. The forward pass is cheap
(0.07 to 0.16 s per problem), so the likely limit is the number of labels, not compute.

**Preparing for an interview or new to the topic?** [NOTES.md](NOTES.md) explains every idea with a picture.

## See it on one example

A model that really understands a problem should give the same answer when only the wording changes. The simplest
check in this repo (`h22_rule.py`) does exactly that. Here is one problem, written for this page:

> A gardener plants $n$ tulips. In rows of 7, there are 3 left over. In rows of 5, there are 2 left over.
> Find the smallest positive $n$. *(Answer: 17)*

```mermaid
flowchart LR
    A[Problem] --> B[Ask the model<br/>4 times]
    A --> C[Rewrite it 6 times,<br/>same answer]
    C --> D[Ask the model<br/>2 times each]
    B --> E[Most common<br/>answer]
    D --> F[How many versions<br/>changed the answer?]
    E --> F
    F --> G{Score<br/>below 0.5?}
    G -- yes --> H[Robust]
    G -- no --> I[Not robust]
```

| Version | What the code changed |
| :-- | :-- |
| rephrase | "Find the smallest positive $n$ such that $n$ tulips leave 3 over when planted in rows of 7, and ..." (by hand) |
| rename | "A gardener plants $s$ tulips. ..." |
| typos (2) | "A gradener plants $n$ tulips. In rows of 7, three are 3 left over. ..." |
| distract (2) | "... A friend mentioned that this kind of question often appears in classroom contests." |

<p align="center"><img src="docs/figures/example_rule.png" alt="Answers to the original problem and six rewrites, and the four steps from answers to the verdict not robust" width="90%"></p>

**The answers are illustrative: we typed them in, no model was run.** The score is real output of `score_problem`:

```
robust: False   spurious_score: 0.625
original_self_consistency: 0.75   perturbation_wrong_fraction: 0.833   pseudo_gold: 17
```

The same problem with other typed-in answers shows what the rule can and cannot tell:

| Answers | Score | Verdict | Lesson |
| :-- | --: | :-- | :-- |
| Change in 5 of 6 versions | 0.625 | not robust | It notices an answer that depends on wording |
| Change in 1 of 6 versions | 0.125 | robust | One slip is forgiven |
| Always 52, which is **wrong** | 0.000 | robust | **It measures "stable", not "correct"** |
| Mostly cut off by the time limit | none | robust (default) | No evidence, so the verdict means nothing |

**A second blind spot: random answers.** If the most common original answer appears in fewer than half of the tries, the verdict is always "robust",
even if every version gives a different answer. The rule needs a check that the model agrees with itself first.

The last row is what happened in practice. In our smoke run on a GPU, long reasoning did not finish in time and
at most 1 of 8 problems got a real score. That is why the study moved to a probe: one forward pass, no answer needed.

## Results

Run `20261211-201417`, 1× H100 NVL, `aimo-interp/train-main-v2` (80 labelled rows, 36 problems).

| Feature set | AUC | 95% CI | p (problem-level permutation) |
| :-- | --: | :-: | --: |
| **Headline:** reader layer 16 + model/effort | 0.641 | [0.42, 0.84] | 0.144 |
| Layer 16 + meta, regress max_drop | 0.691 | [0.49, 0.86] | 0.050 (one of 11 sets tested) |
| Reader scalars (surprisal, entropy) + meta | 0.637 | [0.41, 0.86] | 0.070 |
| Model × effort only | 0.322 | [0.23, 0.44] | 0.856 (labels shuffled by row) |

<sub>`max_drop` is the model's largest fall in accuracy over the rewrites; robust means at most 0.10. In the
figure above, the best layer (0.80) is the best of 32 in one model, and of 128 over four models. Nobody chose it in advance.</sub>

<p align="center"><img src="docs/figures/followups.png" alt="Two follow-up tests whose 98.33% intervals both include zero" width="100%"></p>

<sub>Two follow-ups on public labels (CPU). Left: how far a problem hurts *other* models ranks this model's labels
with AUC 0.97, but on 15 problems the gain over plain text length has a 98.33% interval of [−0.50, +0.95]. Right: high
effort is more robust than medium by +0.028, p = 0.12. Both fail the rules fixed in advance.</sub>

Every number comes from a file in [results/](results/README.md).

## What the null taught us

"The null" is the score you get when there is nothing to find. It is not always 0.5, and it depends on how you shuffle.

| Way to judge a result | What we saw | Can we trust it? |
| :-- | :-- | :-: |
| Distance from AUC 0.5 | Model × effort alone gets 0.32 on the real labels | ✗ |
| Shuffle labels row by row | 10.7% false alarms on made-up noise, should be 5% | ✗ |
| Give each problem another problem's features | 5.3% false alarms on made-up noise | ✓ |

## Try it in one minute

```bash
pip install -e ".[demo]"
python scripts/demo.py      # CPU, about 70 seconds, no download
```

The demo invents 36 problems and 80 rows with **random numbers instead of hidden states**. There is nothing to find.

<p align="center"><img src="docs/figures/demo.png" alt="Made-up data: AUC of 36 random layers, and 20 repeated studies where the best layer averages 0.75" width="100%"></p>

| On made-up noise | AUC | p |
| :-- | --: | --: |
| Layer 18, fixed in advance | 0.60 | 0.09 |
| Best of 36 layers, tested as if it was the only one | 0.69 | 0.04 ✗ wrong |
| Best of 36 layers, against the best of 36 shuffled layers | 0.69 | 0.66 ✓ fair |
| With a planted signal, to prove the test can say yes | 0.83 | 0.01 |

In 20 more noise studies the best layer averages 0.75. **Choosing after looking creates a result from nothing.**

## Quick start

```bash
pip install -e ".[dev]"
pytest -q && ruff check .                  # CPU only, no downloads
python scripts/example_rule.py             # the worked example above
kedro run                                  # the same rule as a small pipeline
python scripts/extract_features.py --help  # hidden states for each model (GPU, ".[gpu]")
python scripts/run_probe.py --help         # probes, nulls, bootstrap CIs (CPU)
```

## Layout

```
NOTES.md                        interview notes: ideas, results, questions
src/math_reasoning_detective/   probe statistics, answer-agreement rule, rewrites
scripts/                        demo, feature extraction, probes, run-3 length probe
results/                        the numbers behind this page (aggregates only)
submission/                     are_robust() entry point and ZIP builder
docs/                           figures, ideas log, research note
```

## Status

The study is closed. The run-3 reasoning-length probe is built and tested but was never executed.
See the [study conclusion](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md) and
[docs/ideas-log.md](docs/ideas-log.md).

> Learning experiments on our own scorers and public data. Not official competition scores; not comparable to leaderboard numbers.

**Sources.** [AIMO-interp starter kit](https://github.com/aimo-interp/getting-started) ·
[participant log](https://github.com/minjuyang56/aimo-interp-log). Attribution in [NOTICE.md](NOTICE.md).
