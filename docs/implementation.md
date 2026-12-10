# Implementation

## Method flow

- `src/math_reasoning_detective/sampling.py` calls a supplied generation function on the original problem and supplied variants, then parses each response with a caller-provided answer parser.
- `src/math_reasoning_detective/h22_rule.py` computes original self-consistency and the fraction of variant majorities that disagree with the pseudo-gold. The product is compared with the fixed 0.5 threshold.
- `src/math_reasoning_detective/stages_h22.py` exposes the rule as a Kedro flow over recorded answer bundles.

The input variant families should preserve the answer. Do not include constant-changing edits in the primary score. The source method uses majority answers within each variant, so repeated samples for a variant stay grouped in the input.

## Use

```bash
pip install -e .
kedro run
```

For model calls, pass a `generate(text)` function and a `parse_answer(response)` function to `collect_answer_bundle` or `predict_batch`. The caller must supply independently verified answer-preserving rewrites. The checked-in Kedro example is synthetic.

## Limits and attribution

Without a known answer, original majority agreement is only self-consistency. A model can be consistently wrong. This rule reproduces one method described in the public [AIMO interpretability experiment log](https://github.com/minjuyang56/aimo-interp-log); it does not reproduce the team's full probing experiments, private compute runs, or final ranking. The [official starter kit](https://github.com/aimo-interp/getting-started) defines the competition interface.
