<h1 align="center">Math Reasoning Detective</h1>

<p align="center"><i>Can one forward pass tell whether a model's maths answer survives rephrasing?</i></p>

<p align="center"><img alt="NeurIPS 2026: AIMO-interp" src="https://img.shields.io/badge/NeurIPS%202026-AIMO--interp-4c6ef5"> <img alt="status: concluded" src="https://img.shields.io/badge/status-concluded-lightgrey"> <img alt="tests: 47 passed" src="https://img.shields.io/badge/tests-47%20passed-2ea44f"> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/probe_layers.png" alt="Probe AUC by layer depth for four models, and pre-specified feature sets against their permutation nulls" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** No. A hidden-state probe on 80 public labels reached AUC 0.641, below its own permutation null
(p = 0.144; the rule fixed in advance was p < 0.05). The best single layer looks strong (AUC 0.80), but random
features reach the same at the best of 36 layers. With 80 labels, the bottleneck is data, not compute.

## Results

Run `20261211-201417`, 1× H100 NVL, `aimo-interp/train-main-v2` (80 labelled rows, 36 problems).

| Feature set | AUC | 95% CI | p (problem-level permutation) |
| :-- | --: | :-: | --: |
| **Headline:** reader layer 16 + model/effort | 0.641 | [0.42, 0.84] | 0.144 |
| Layer 16 + meta, regress max_drop | 0.691 | [0.49, 0.86] | 0.050 (9 tests) |
| Reader scalars (surprisal, entropy) + meta | 0.637 | [0.41, 0.86] | 0.070 |
| Model × effort only | 0.322 | [0.23, 0.44] | 0.856 |

<p align="center"><img src="https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/runs/refinement-r6/plots/math_shared.png" alt="Shared fragility test against its permutation null" width="100%"></p>
<p align="center"><img src="https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/runs/refinement-r6/plots/math_effort.png" alt="Medium vs high reasoning effort, per problem" width="100%"></p>

<sub>Two follow-ups on public labels (CPU). Top: other models' labels predict this model's label, AUC 0.97 on 15
problems, but the paired CI [−0.50, +0.95] crosses zero. Bottom: high effort is more robust than medium by +0.028,
p = 0.12. Both fail their pre-registered rules.</sub>

## What the null taught us

| Null | Result on random features | Calibrated? |
| :-- | :-- | :-: |
| Distance from AUC 0.5 | Base-rate features sit at 0.32 | ✗ |
| Row-level label shuffle | p = 0.02 on pure noise | ✗ |
| Problem-level feature permutation | ≤ 1 of 6 seeds below 0.05 | ✓ |

## Quick start

```bash
pip install -e .
PYTHONPATH=src python -m pytest -q tests   # 47 tests, CPU only
python scripts/extract_features.py --help  # hidden states for each model (GPU)
python scripts/run_probe.py --help         # probes, nulls, bootstrap CIs (CPU)
```

## Layout

```
src/math_reasoning_detective/   probe statistics, H22 answer-agreement rule, perturbations
scripts/                        feature extraction, probes, run-3 length probe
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
