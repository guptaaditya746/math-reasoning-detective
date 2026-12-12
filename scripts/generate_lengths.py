"""One capped sample per problem: how long the model reasons and whether it finishes.

Usage:
  python scripts/generate_lengths.py --problems math_l5.jsonl --model Qwen/Qwen3.5-4B --out gens/ \
      [--max-new-tokens 4096] [--batch-size 32] [--time-budget 1800] [--offline]

--problems: a .jsonl/.json list with a "problem" field (optional "answer"), or the
train-main-v2 parquet (its unique problems are used). Sampling follows the organisers'
label settings (temperature 1.0, top-k 40, top-p 0.95). Output, one line per problem:

  <out>/<model>__<effort>.gens.jsonl
     problem, new_tokens (capped), terminated (stopped with EOS before the cap),
     boxed (last \\boxed{...} answer or null), correct (if a reference answer exists)

These are FREE labels: no robustness labels are needed. Rows already in the file are
skipped, so an interrupted run resumes. --time-budget stops cleanly after that many seconds.
"""
import argparse
import json
import os
import pathlib
import sys
import time

SUFFIX = "\n\nPut the final answer in \\boxed{}."
C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "off": "\033[0m"}


def safe_name(model_id, effort):
    return f"{model_id.replace('/', '__')}__{effort}"


def last_boxed(text):
    """Content of the last \\boxed{...}, with nested braces; None if there is none."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, index = 0, start + len("\\boxed{")
    begin = index
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            if depth == 0:
                return text[begin:index].strip()
            depth -= 1
        index += 1
    return None


def normalise(answer):
    if answer is None:
        return None
    text = str(answer).strip().strip("$").replace(" ", "").replace("\\!", "")
    text = text.replace("\\left", "").replace("\\right", "").replace("dfrac", "frac").replace("tfrac", "frac")
    return text.rstrip(".")


def load_problems(path):
    path = pathlib.Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    elif path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    seen, out = set(), []
    for row in rows:
        if row["problem"] not in seen:
            seen.add(row["problem"])
            out.append({"problem": row["problem"], "answer": row.get("answer")})
    return out


def trim(token_ids, eos_ids, pad_id):
    """(length, terminated) of one generated row, cut at the first EOS."""
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return index + 1, True
    row = list(token_ids)
    while row and pad_id is not None and row[-1] == pad_id:
        row.pop()
    return len(row), False


def build_prompt(tokenizer, problem, effort):
    options = {"reasoning_effort": effort} if effort in ("low", "medium", "high") else {}
    messages = [{"role": "user", "content": problem + SUFFIX}]
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **options)
    except Exception:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="default")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--time-budget", type=float, default=0, help="seconds; 0 = no limit")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    problems = load_problems(args.problems)[: args.limit or None]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{safe_name(args.model, args.effort)}.gens.jsonl"
    done = set()
    if target.exists():
        done = {json.loads(line)["problem"] for line in target.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [p for p in problems if p["problem"] not in done]
    print(f"{C['step']}▶ {args.model}: {len(todo)} of {len(problems)} problems to generate, cap "
          f"{args.max_new_tokens} tokens, batch {args.batch_size}{C['off']}", flush=True)
    if not todo:
        return 0
    # CPU dry run of the cluster driver only: load a tiny stand-in, keep the real model's file name.
    weights = os.environ.get("DRY_RUN_MODEL_OVERRIDE") or args.model
    if weights != args.model:
        print(f"{C['warn']}DRY RUN: loading {weights} in place of {args.model}; outputs are not results{C['off']}")
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=args.offline, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(weights, dtype=dtype, device_map="auto",
                                                 local_files_only=args.offline).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set([eos] if isinstance(eos, int) else list(eos or [tokenizer.eos_token_id]))
    pad_id = None if tokenizer.pad_token_id in eos_ids else tokenizer.pad_token_id
    print(f"  loaded in {time.time() - started:.0f}s", flush=True)

    prompts = [(p, build_prompt(tokenizer, p["problem"], args.effort)) for p in todo]
    prompts.sort(key=lambda item: len(item[1]))  # similar lengths per batch, less padding
    tokens_total, finished = 0, 0
    with target.open("a", encoding="utf-8") as handle:
        for start in range(0, len(prompts), args.batch_size):
            if args.time_budget and time.time() - started > args.time_budget:
                print(f"{C['warn']}⚠ time budget reached after {finished} problems; stopping cleanly{C['off']}")
                break
            batch = prompts[start:start + args.batch_size]
            encoded = tokenizer([text for _, text in batch], return_tensors="pt", padding=True,
                                add_special_tokens=False).to(model.device)
            t0 = time.time()
            with torch.inference_mode():
                output = model.generate(**encoded, do_sample=True, temperature=1.0, top_k=40, top_p=0.95,
                                        max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            generated = output[:, encoded["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for (problem, _), row, text in zip(batch, generated.tolist(), texts):
                length, terminated = trim(row, eos_ids, pad_id)
                if weights != args.model:  # DRY RUN ONLY: a random tiny model never stops, so fake a stop
                    import zlib  # point (seeded by the problem) to give the probe some length variation

                    stop = 1 + zlib.crc32(problem["problem"].encode()) % args.max_new_tokens
                    length, terminated = min(length, stop), stop < length or terminated
                boxed = last_boxed(text)
                record = {"problem": problem["problem"], "new_tokens": length, "terminated": terminated,
                          "boxed": boxed, "cap": args.max_new_tokens}
                if problem.get("answer") is not None:
                    record["correct"] = normalise(boxed) == normalise(problem["answer"])
                handle.write(json.dumps(record) + "\n")
                tokens_total += length
            handle.flush()
            finished += len(batch)
            rate = tokens_total / max(1e-9, time.time() - started)
            done_flags = sum(1 for r in generated.tolist() if trim(r, eos_ids, pad_id)[1])
            print(f"  {finished:4d}/{len(prompts)}  batch {time.time() - t0:6.1f}s  "
                  f"{done_flags}/{len(batch)} finished under the cap  {rate:7.0f} tok/s overall", flush=True)
    print(f"{C['ok']}✔ {target} ({finished} new rows, {time.time() - started:.0f}s){C['off']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
