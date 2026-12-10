"""Entry point for the AIMO Interpretability Challenge: `are_robust`.

Built from the H22 answer-agreement rule. It must run offline with only the standard
library, PyTorch and Transformers, so it imports nothing else. Copy the
`math_reasoning_detective` package next to this file (see `build_zip.py`).

Status: not run. Generation settings, budget handling and the neutral default are
untested guesses; the public log reports that this rule scored near chance on its
small label set, so expect a weak predictor, not a leaderboard entry.
"""
import os

from math_reasoning_detective.answers import extract_answer
from math_reasoning_detective.perturbations import rule_perturbations
from math_reasoning_detective.sampling import collect_answer_bundle

ORIGINAL_SAMPLES = int(os.environ.get("H22_ORIGINAL_SAMPLES", 4))
VARIANT_SAMPLES = int(os.environ.get("H22_VARIANT_SAMPLES", 2))
MAX_NEW_TOKENS = int(os.environ.get("H22_MAX_NEW_TOKENS", 4096))
NEUTRAL_DEFAULT = True  # used when too few finished samples exist to score a problem


def _make_generate(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    stop_ids = {tokenizer.eos_token_id}
    extra = getattr(model.generation_config, "eos_token_id", None)
    stop_ids.update([extra] if isinstance(extra, int) else (extra or []))

    def generate(problem):
        messages = [{"role": "user", "content": problem + "\n\nPut the final answer in \\boxed{}."}]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        if not hasattr(prompt, "shape"):  # some versions return a mapping
            prompt = prompt["input_ids"]
        prompt = prompt.to(model.device)
        with torch.inference_mode():
            output = model.generate(
                prompt, do_sample=True, temperature=0.7, top_p=0.95,
                max_new_tokens=MAX_NEW_TOKENS,
            )
        new = output[0, prompt.shape[1]:].tolist()
        if not new or new[-1] not in stop_ids:
            return None  # hit the cap: unfinished, excluded rather than counted wrong
        return tokenizer.decode(new, skip_special_tokens=True)

    return generate


def are_robust(model_id, *args):
    """Official call is (model_id, reasoning_effort, problems); (model_id, problems) also works."""
    problems = list(args[-1])
    generate = _make_generate(model_id)
    predictions = []
    for problem in problems:
        perturbations = rule_perturbations(problem)
        if not perturbations:
            predictions.append(NEUTRAL_DEFAULT)
            continue
        result = collect_answer_bundle(
            "problem", problem, perturbations, generate, extract_answer,
            original_samples=ORIGINAL_SAMPLES, samples_per_perturbation=VARIANT_SAMPLES,
        )
        predictions.append(bool(result["robust"]))
    return predictions
