"""Entry point for the AIMO Interpretability Challenge: `are_robust`.

Built from the H22 answer-agreement rule. It must run offline with only the standard
library, PyTorch and Transformers, so it imports nothing else. Copy the
`math_reasoning_detective` package next to this file (see `build_zip.py`).

Time: the rules give 3600 s for the whole prediction run, so a global budget
(`H22_TIME_BUDGET`, default 3000 s, counted from the first call) is split evenly over
the problems still to do. Samples past a problem's deadline are recorded as unfinished
and the problem falls back to the neutral default. Several samples are drawn per
batched generate call to save time.

Status: run once on 8 easy smoke problems (see docs/ideas-log.md). At most 1 of 8 got a
real score, because the reasoning did not finish in time; the rest got the neutral
default. Never scored on the official labels. The public log reports that this rule was
near chance on its small label set, so expect a weak predictor, not a leaderboard entry.
"""
import os
import time

from math_reasoning_detective.answers import extract_answer
from math_reasoning_detective.perturbations import rule_perturbations
from math_reasoning_detective.sampling import collect_answer_bundle

ORIGINAL_SAMPLES = int(os.environ.get("H22_ORIGINAL_SAMPLES", 4))
VARIANT_SAMPLES = int(os.environ.get("H22_VARIANT_SAMPLES", 2))
MAX_NEW_TOKENS = int(os.environ.get("H22_MAX_NEW_TOKENS", 4096))
TIME_BUDGET = float(os.environ.get("H22_TIME_BUDGET", 3000))
_RUN_START = None  # set on the first call; the limit covers every batch in the run
NEUTRAL_DEFAULT = True  # used when too few finished samples exist to score a problem


def _load(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    return torch, tokenizer, model


def _template_options(reasoning_effort):
    """Pass every named effort on; chat templates without the option ignore it."""
    return {"reasoning_effort": reasoning_effort} if reasoning_effort in ("low", "medium", "high") else {}


def _make_generators(model_id, reasoning_effort="default"):
    torch, tokenizer, model = _load(model_id)
    stop_ids = {tokenizer.eos_token_id}
    extra = getattr(model.generation_config, "eos_token_id", None)
    stop_ids.update([extra] if isinstance(extra, int) else (extra or []))
    stop_ids.discard(None)
    template_options = _template_options(reasoning_effort)

    def generate_many(problem, count, max_time=None):
        messages = [{"role": "user", "content": problem + "\n\nPut the final answer in \\boxed{}."}]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", **template_options
        )
        if not hasattr(prompt, "shape"):  # some versions return a mapping
            prompt = prompt["input_ids"]
        prompt = prompt.to(model.device)
        options = {"max_time": float(max_time)} if max_time else {}
        with torch.inference_mode():
            output = model.generate(
                prompt, do_sample=True, temperature=0.7, top_p=0.95,
                max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=int(count), **options,
            )
        results = []
        for row in output:
            new = row[prompt.shape[1]:].tolist()
            # Padding follows the first stop token in a batch, so look for a stop token
            # anywhere; no stop token means the cap or the time limit cut it off.
            if not any(token in stop_ids for token in new):
                results.append(None)
            else:
                results.append(tokenizer.decode(new, skip_special_tokens=True))
        return results

    return generate_many


def are_robust(model_id, *args):
    """Official call is (model_id, reasoning_effort, problems); (model_id, problems) also works."""
    global _RUN_START
    if _RUN_START is None:
        _RUN_START = time.monotonic()
    problems = list(args[-1])
    effort = args[0] if len(args) > 1 and isinstance(args[0], str) else "default"
    generate_many = _make_generators(model_id, effort)
    run_deadline = _RUN_START + TIME_BUDGET
    predictions = []
    for index, problem in enumerate(problems):
        now = time.monotonic()
        share = max(0.0, run_deadline - now) / (len(problems) - index)
        deadline = now + share  # unused time rolls forward to later problems
        perturbations = rule_perturbations(problem)
        if not perturbations or share <= 0:
            predictions.append(NEUTRAL_DEFAULT)
            continue

        def limited(text, count, _deadline=deadline):
            return generate_many(text, count, max_time=max(1.0, _deadline - time.monotonic()))

        result = collect_answer_bundle(
            "problem", problem, perturbations, None, extract_answer,
            original_samples=ORIGINAL_SAMPLES, samples_per_perturbation=VARIANT_SAMPLES,
            generate_many=limited, deadline=deadline,
        )
        predictions.append(bool(result["robust"]))
    return predictions
