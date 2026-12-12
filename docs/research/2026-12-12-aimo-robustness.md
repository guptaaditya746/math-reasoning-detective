# AIMO-interp: predicting robustness — research note (2026-12-12)

Web research only. Pages were read through a fetch service, often as stored copies (Sep–Dec 2026). **UNVERIFIED** = not confirmed in the source itself.

## 1. What was published

- **Task** ([site](https://aimo-interp.github.io/), [getting-started](https://raw.githubusercontent.com/aimo-interp/getting-started/main/README.md)): metric is accuracy; Main and Small tracks; offline, 3600 s. Labels were sampled at temperature 1.0, top_k 40, top_p 0.95.
- **Data** ([card](https://huggingface.co/datasets/aimo-interp/train-main-v2)): 82 rows, 71 labelled (52 robust, 19 not), not 80. Robust iff drop ≤ 0.10, non-robust iff ≥ 0.25; in-between rows are null. Licence "other". Perturbation types (rephrase, rename, typos, distract, domain, expert): [val-sample](https://huggingface.co/datasets/aimo-interp/val-sample).
- **Organiser baselines** ([arXiv 2607.13899](https://arxiv.org/abs/2607.13899), DeepSeek-R1-0528-Qwen3-8B, 10-fold CV): probing 58.4% ± 7.5; uncertainty during chain-of-thought 69.2% ± 10.1.
- **No final leaderboard or winners list found.** Scores below are participants' readings of the validation board (Main 21 cases, Small 14).
- **minjuyang56/aimo-interp-log** ([report](https://raw.githubusercontent.com/minjuyang56/aimo-interp-log/main/reports/aimo_interp_report.tex)): negative. On 33 problem-level labels: constant 0.606; length rule 0.636 (AUC 0.671); mid-generation probe AUC 0.872 on its own k=8 labels but 0.57–0.61 on official ones; about 25% of labels flipped on re-run. Only natural termination on Olmo (AUC 0.850) beat its null.
- **Best self-reported**: EconLearn 17/21 Main, 9–10/14 Small, using natural-termination counts, gpt-oss low-effort self-agreement and priors ([README](https://raw.githubusercontent.com/EconLearn/aimo-interp-difficulty-vs-fragility/main/README.md)). Raj-Taware 10/14 Small with a self-perturbation hidden-state stability probe ([README](https://raw.githubusercontent.com/Raj-Taware/aimo-interp-log/main/README.md)). BakeNekos: probe for reasoning length trained on 497 unlabelled olympiad problems, 28/34 small-model rows against 18 for constants ([arXiv 2611.38628](https://arxiv.org/abs/2611.38628)); its full text reports AUC 0.88 [0.71, 1.00] and a sign reversal on MATH (AUC 0.346) — UNVERIFIED beyond the abstract's "reverses on a second population".

## 2. Probe literature

| Signal | AUROC | Train labels | Source |
|---|---|---|---|
| Pre-generation linear probe, maths | 0.68–0.84 | 598–6,000 | [2602.09924](https://arxiv.org/html/2602.09924) |
| Same, gpt-oss-20b low / medium / high | 0.78 / 0.70 / 0.64 | same | same |
| Same, MATH-trained, tested on GSM8K | 0.52–0.73 | — | same |
| TF-IDF / length baselines | 0.58–0.72 / 0.46–0.73 | — | same |
| After 4 reasoning tokens, Qwen3-8B | 0.84 | 1,500 | [2511.14773](https://arxiv.org/abs/2511.14773) |
| Reasoning-chunk probes, R1-distill-8B | 0.82–0.84 | ≤1,000 | [2504.05419](https://arxiv.org/abs/2504.05419) |
| Semantic-entropy probes (QA only) | matches accuracy probes | 2,000 | [2406.15927](https://arxiv.org/abs/2406.15927) |

- Predicting paraphrase sensitivity specifically: near chance for perplexity and hidden-state probes ([2406.10248](https://arxiv.org/abs/2406.10248)); 0.76 on 135 families but not separable from an entropy baseline ([2611.19403](https://arxiv.org/abs/2611.19403)).
- Smallest label count with support: about 160 for a difference-of-means direction on factual QA; the same direction stayed at chance on GSM8K ([2509.10625](https://arxiv.org/abs/2509.10625)).
- Our 0.64 matches the weak cells above; no source shows reliable probes from 36 groups.

## 3. More labels

No per-problem, per-model results were found for any perturbation set; labels must be generated.

| Set | Size | Licence as stated | URL |
|---|---|---|---|
| MATH-Perturb (level 5) | 279 seeds × 2 | Apache-2.0 | [GitHub](https://github.com/Kaffaljidhmah2/MATH-Perturb) |
| GSM-Plus (includes rephrasing) | 1,319 × 8 | cc-by-sa-4.0 | [HF](https://huggingface.co/datasets/qintongli/GSM-Plus) |
| UGMathBench | 5,062 × 3 | gpl-3.0 | [HF](https://huggingface.co/datasets/UGMathBench/ugmathbench) |
| MathCheck | 1K–10K rows | cc-by-4.0 | [HF](https://huggingface.co/datasets/PremiLab-Math/MathCheck) |
| Putnam-AXIOM | 522 + 100 | Apache 2.0, gated | [HF](https://huggingface.co/datasets/Putnam-AXIOM/putnam-axiom-dataset) |
| VAR-MATH (AMC/AIME) | 86 → 439 | none stated | [GitHub](https://github.com/nigelyaoj/VAR-MATH) |

- Most sets change numbers or difficulty; only GSM-Plus rephrasing and MathCheck preserve the answer. GSM-level sets are probably at ceiling for these models (inference).
- MathArena releases repeated attempts on unperturbed problems (33,600, cc-by-nc-sa-4.0): [HF](https://huggingface.co/datasets/MathArena/smallmath_outputs).
- Model licences: [DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) MIT; [Olmo-3-7B-Think](https://huggingface.co/allenai/Olmo-3-7B-Think) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) Apache-2.0; Skywork-OR1-Math-7B licence UNVERIFIED.
- Throughput: no citable vLLM figure. Estimate (UNVERIFIED): 2,000–5,000 samples per hour for an 8B model at 5–12K tokens. The standard error of a drop at N=16 is about 0.18 by the binomial formula ([2411.00640](https://arxiv.org/abs/2411.00640)), so use extreme labels or regress on the drop.

## 4. Plan for one H100 night

A null AUC has a standard error near 0.065 at n=80 (estimate), so train elsewhere and spend the official labels on one pre-registered test.

1. Fix layer, token position and sign before looking at official labels.
2. Train on a free proxy (reasoning length, solve rate) or on self-made labels.
3. Run one grouped [permutation test](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html) on the 71 rows, with length and TF-IDF as controls.
4. Report in-distribution significance on self-made labels separately; transfer to official labels failed for one team.

## Ranked experiments

1. **Label-free reasoning-length probe, then one official test.** One capped sample per problem on about 500 olympiad problems for the four small models; ridge probe on prompt states. Expected: AUC 0.65–0.85 on the 34 small-model rows, with sign-flip risk. Cost: 2–3 h. Needs: MATH ([mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math) says MIT; UNVERIFIED), [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), scikit-learn (BSD-3).
2. **Natural-termination and early-reasoning features.** Does the model finish under a 10K-token cap; state after the first few thinking tokens. Expected: the only family that beat a null (Olmo 0.850). Cost: 1–2 h. Needs: official rows (licence "other").
3. **Self-generated labels with the organisers' sampling settings.** DeepSeek-8B on MATH-Perturb plus own rephrasings, 150 seeds × 5 versions × 16 samples; regress on the drop. Expected: grouped-CV AUC 0.60–0.75, significant at this n; transfer uncertain. Cost: 4–6 h. Needs: MATH-Perturb (Apache-2.0).
4. **Surface controls.** Length, TF-IDF, per-model constants under the same test. Expected: AUC about 0.67; the bar to clear. Cost: 0 h.
5. **Paraphrase representation stability.** Hidden-state distance between a problem and self-made rephrasings. Expected: weak (Spearman 0.36 elsewhere, [2503.01345](https://arxiv.org/abs/2503.01345)). Cost: 1 h.
