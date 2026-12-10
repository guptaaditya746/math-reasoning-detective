# Implementation status

Exploratory analysis of recorded answers only. It does not reproduce the AIMO submission or infer the competition's hidden robustness labels.

## Reference

https://github.com/minjuyang56/aimo-interp-log

## Project layout

- `src/math_reasoning_detective/stages.py`: individual processing steps.
- `src/math_reasoning_detective/pipeline_registry.py`: pipeline ordering.
- `conf/base/parameters.yml`: example configuration.

## Setup

Install with `pip install -e .`, then use `kedro run` from the repository root. This project has not yet been executed or benchmarked.
