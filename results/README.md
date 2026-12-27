# Results behind every number

Only aggregates are stored here: no problem texts, no answers, no rows of the dataset (its licence is "other").

| File | What it holds | Real or made up? | Origin |
| :-- | :-- | :-- | :-- |
| `run-20261211-201417/report.json`, `report.md` | AUC, intervals and p-values of 11 feature sets, AUC of every layer, timing | **Real.** The only GPU run | Unchanged copy from [physics-through-ai-eyes](https://github.com/guptaaditya746/physics-through-ai-eyes) `runs/20261211-201417/math/probe/`, commit `5937461` |
| `followups.json` | Two follow-up tests on public labels: shared fragility, reasoning effort | **Real.** CPU | Same repo, `runs/refinement-r6/real_cpu.json`, commit `9ee970a`. The 13 per-problem differences were removed; only their signs are counted |
| `demo.json` | One noise study, 20 repeats, one planted signal | Made up | `python scripts/demo.py` |
| `null_calibration.json` | False alarms of two shuffles on 300 noise studies | Made up | `python scripts/null_calibration.py` |
| `example_rule.json` | One own problem followed through the rule | Own problem, answers typed by hand | `python scripts/example_rule.py` |

Not saved anywhere, so only quoted from the [ideas log](../docs/ideas-log.md): the first checks on random features
(best of 36 layers 0.72-0.80; row shuffle p = 0.02) and the smoke run of the submission code (0 of 8 and 1 of 8 problems scored).
