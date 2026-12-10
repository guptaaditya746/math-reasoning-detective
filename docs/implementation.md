# Implementation

## Method flow

- `src/math_reasoning_detective/sampling.py` calls a supplied generation function on the original problem and supplied variants, then parses each response with a caller-provided answer parser.
- `src/math_reasoning_detective/h22_rule.py` computes original self-consistency and the fraction of variant majorities that disagree with the pseudo-gold. The product is compared with the fixed 0.5 threshold.
- `src/math_reasoning_detective/stages_h22.py` exposes the rule as a Kedro flow over recorded answer bundles.

The input variant families should preserve the answer. Do not include constant-changing edits in the primary score. The source method uses majority answers within each variant, so repeated samples for a variant stay grouped in the input.

## Added modules

- `perturbations.py`: rename/typos/distractor rewrites written for this repository (the log's repository has no license, so none of its code is used) and `numbers_preserved`.
- `answers.py`: `\boxed{}` / `ANSWER:` extraction.
- `submission/solution.py` and `submission/build_zip.py`: official `are_robust` interface and packaging. The official evaluation is offline with a fixed library set, so the adapter imports only the standard library, torch and transformers. The starter kit limits the whole prediction run to 3600 seconds, so the adapter keeps a global budget (`H22_TIME_BUDGET`, default 3000 s from the first call, split evenly across the problems still to do, unused time rolling forward). Past a problem's deadline, samples are recorded as unfinished and the problem falls back to a neutral `True`. Samples are drawn in batches (`num_return_sequences`), and `max_time` stops a long generation. `H22_ORIGINAL_SAMPLES`, `H22_VARIANT_SAMPLES` and `H22_MAX_NEW_TOKENS` still set the sampling effort. The budget is an unmeasured guess: with long reasoning chains most problems may finish too few samples and take the neutral default, which would make the output nearly constant. Model loading uses `local_files_only=True`, as the offline runtime requires.
- Differences from the log's implementation: ties between equally common answers resolve alphabetically instead of by first occurrence, and rewrites are our own, so scores are not comparable with theirs.

## Use

```bash
pip install -e .
kedro run
```

For model calls, pass a `generate(text)` function and a `parse_answer(response)` function to `collect_answer_bundle` or `predict_batch`. The caller must supply independently verified answer-preserving rewrites. The checked-in Kedro example is synthetic.

## Limits and attribution

Without a known answer, original majority agreement is only self-consistency. A model can be consistently wrong. This rule reproduces one method described in the public [AIMO interpretability experiment log](https://github.com/minjuyang56/aimo-interp-log); it does not reproduce the team's full probing experiments, private compute runs, or final ranking. The [official starter kit](https://github.com/aimo-interp/getting-started) defines the competition interface.
