# Math Reasoning Detective

## The problem

When an AI gets a maths problem right, did it use a reliable method, or did it depend on a fragile clue? A correct answer alone does not tell us.

The AIMO Interpretability Challenge asks us to predict whether a model answers a particular problem robustly. A robust model keeps performing when the problem is changed in ways that preserve its essential reasoning.

## Example

Imagine an AI solves a word problem about apples. If the names or wording change while the maths stays the same, does the model still solve it? A detective system tries to predict whether its answer will hold up.

## Published participant solution

[Participant code and experiment logs](https://github.com/minjuyang56/aimo-interp-log) document submissions and mostly negative results. Its final ranking is not verified.

## Sources

- [Official competition](https://aimo-interp.github.io/)
- [Official starter kit](https://github.com/aimo-interp/getting-started)

## Status

An initial learning baseline is included. See [implementation details](docs/implementation.md) for what it does and what remains unfinished.
