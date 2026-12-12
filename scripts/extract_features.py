"""One forward pass per problem: final-token hidden state at every layer, plus cheap scalars.

Usage:
  python scripts/extract_features.py --data train-main-v2.parquet --model Qwen/Qwen3.5-4B \
      --out features/ [--effort default] [--limit 5]

For each unique problem in the parquet, the prompt is built the same way as
`submission/solution.py` (problem + "Put the final answer in \\boxed{}", chat template,
generation prompt) and run through the model ONCE, without generating. Saved per model:

  <out>/<model with / -> __>__<effort>.npz
     problems        (n,)            the problem texts, in parquet order of first appearance
     hidden          (n, L+1, d)     float16, final prompt token, embeddings + every layer
     scalars         (n, k)          float32, see SCALAR_NAMES
  <same>.json        model, effort, layers, hidden size, load seconds, seconds per prompt

Timing matters: the competition caps the WHOLE prediction run at 3600 s, so the json also
projects how many prompts fit in that cap. Needs a GPU and the model in the HF cache.
"""
import argparse
import json
import os
import pathlib
import sys
import time

SCALAR_NAMES = ("prompt_tokens", "prompt_nll_mean", "prompt_nll_max", "final_entropy",
                "final_top1_prob", "hidden_norm_mid", "hidden_norm_last")
SUFFIX = "\n\nPut the final answer in \\boxed{}."
CAP_SECONDS = 3600

C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "dim": "\033[2m", "off": "\033[0m"}


def safe_name(model_id, effort):
    return f"{model_id.replace('/', '__')}__{effort}"


def unique_problems(rows):
    seen, problems = set(), []
    for row in rows:
        if row["problem"] not in seen:
            seen.add(row["problem"])
            problems.append(row["problem"])
    return problems


def build_prompt(tokenizer, problem, effort):
    options = {"reasoning_effort": effort} if effort in ("low", "medium", "high") else {}
    messages = [{"role": "user", "content": problem + SUFFIX}]
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **options)
    except Exception:  # a template without that option
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="train-main-v2 parquet, or a .jsonl/.json list with a problem field")
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="default")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, help="Only the first N problems (timing check)")
    parser.add_argument("--offline", action="store_true", help="local_files_only, as the official runtime")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--name-suffix", default="", help="added to the output file name, e.g. __math")
    args = parser.parse_args()

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.data.endswith(".parquet"):
        rows = pq.read_table(args.data).to_pylist()
    elif args.data.endswith(".jsonl"):
        rows = [json.loads(line) for line in pathlib.Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(pathlib.Path(args.data).read_text(encoding="utf-8"))
    problems = unique_problems(rows)
    if args.limit:
        problems = problems[: args.limit]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = safe_name(args.model, args.effort) + args.name_suffix
    print(f"{C['step']}▶ {args.model} (effort {args.effort}): {len(problems)} problems{C['off']}", flush=True)

    # CPU dry run of the cluster driver only: load a tiny stand-in, keep the real model's file name.
    weights = os.environ.get("DRY_RUN_MODEL_OVERRIDE") or args.model
    if weights != args.model:
        print(f"{C['warn']}DRY RUN: loading {weights} in place of {args.model}; outputs are not results{C['off']}")
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=args.offline)
    model = AutoModelForCausalLM.from_pretrained(
        weights, dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype],
        device_map="auto", local_files_only=args.offline).eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_seconds = time.time() - started
    print(f"  loaded in {load_seconds:.1f}s on {next(model.parameters()).device}", flush=True)

    hidden_rows, scalar_rows, seconds = [], [], []
    for index, problem in enumerate(problems, start=1):
        prompt = build_prompt(tokenizer, problem, args.effort)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        t0 = time.time()
        with torch.inference_mode():
            output = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds.append(time.time() - t0)
        states = torch.stack([h[0, -1, :] for h in output.hidden_states]).float()  # (L+1, d)
        logits = output.logits[0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        token_nll = -log_probs[:-1].gather(1, ids[0, 1:, None]).squeeze(1)  # how surprising the prompt is
        final = log_probs[-1]
        entropy = float(-(final.exp() * final).sum())
        mid = states.shape[0] // 2
        scalar_rows.append([ids.shape[1], float(token_nll.mean()), float(token_nll.max()), entropy,
                            float(final.exp().max()), float(states[mid].norm()), float(states[-1].norm())])
        hidden_rows.append(states.cpu().numpy().astype(np.float16))
        if index == 1 or index % 10 == 0 or index == len(problems):
            print(f"  {index:3d}/{len(problems)}  {ids.shape[1]:5d} tokens  {seconds[-1]:.3f}s  "
                  f"final entropy {entropy:.2f}", flush=True)

    hidden = np.stack(hidden_rows)
    if not np.isfinite(hidden.astype(np.float32)).all():
        print(f"{C['warn']}⚠ non-finite values in hidden states{C['off']}")
    np.savez_compressed(out / f"{name}.npz", problems=np.array(problems, dtype=str), hidden=hidden,
                        scalars=np.array(scalar_rows, dtype=np.float32), scalar_names=np.array(SCALAR_NAMES))
    per_prompt = sum(seconds[1:]) / max(1, len(seconds) - 1) if len(seconds) > 1 else seconds[0]
    meta = {"model": args.model, "effort": args.effort, "problems": len(problems),
            "layers_plus_embeddings": int(hidden.shape[1]), "hidden_size": int(hidden.shape[2]),
            "load_seconds": round(load_seconds, 1), "seconds_per_prompt": round(per_prompt, 4),
            "first_prompt_seconds": round(seconds[0], 3),
            "projected_prompts_in_cap": int((CAP_SECONDS - load_seconds) / per_prompt) if per_prompt > 0 else None,
            "cap_seconds": CAP_SECONDS}
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"{C['ok']}✔ {name}: {hidden.shape} saved; {per_prompt:.3f}s per prompt after warm-up; "
          f"about {meta['projected_prompts_in_cap']} prompts fit in the {CAP_SECONDS}s cap after loading{C['off']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
