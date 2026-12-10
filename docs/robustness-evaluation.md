# Robustness evaluation plan

A correct final number is not enough to show that a model used reliable reasoning. This project is a learning scaffold for studying that distinction.

## One item, several forms

Represent a problem family with:

- a family identifier;
- the original problem and its reference answer;
- one or more controlled variants;
- the transformation applied to each variant;
- the expected answer after the transformation;
- the model response and parsed answer for each form.

A transformation should preserve the mathematical structure while changing a surface feature, such as names or irrelevant wording. Record the transformation explicitly so a reviewer can check that it did not alter the underlying problem.

## Simple baseline

For each family, compare the parsed answer on the original problem with the expected answers for its variants. Report answer agreement and correctness as separate quantities. Agreement alone is not proof of correct reasoning: a model can repeat the same wrong answer across every version.

Do not call this baseline a robustness label unless it is evaluated against the competition's ground-truth labels and prescribed split.

## Evaluation sequence

1. Validate each original and variant against its answer key.
2. Check that variants preserve the intended mathematical task.
3. Keep all versions from a family in the same data split.
4. Ask the same model with consistent generation settings.
5. Parse answers with a documented parser; retain raw text for audit.
6. Compare the baseline against the official starter methods using the official metric.

## Current scope and attribution

The current starter code compares recorded answers; it does not generate variants, query a model, inspect activations, or reproduce competition rankings. The [AIMO Interpretability starter kit](https://github.com/aimo-interp/getting-started) defines the official starting point. The public [participant experiment log](https://github.com/minjuyang56/aimo-interp-log) is linked as related work; no code from it is included here.
