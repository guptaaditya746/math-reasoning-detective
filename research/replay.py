"""Paired replay of precomputed scores. Uses only local inputs unless explicitly logged."""
import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "study.json").read_text())
FIELDS = ["split", "group", "case", "setting", "baseline", "candidate"]
SETTINGS = [str(x) for x in PLAN["grid"]]
SIGN = 1 if PLAN["direction"] == "max" else -1


def fixture(path, scenario):
    """Generate score-level controls, with shared noise within groups."""
    rng = random.Random(31)
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split in ("dev", "test"):
            for group in range(24):
                noise = rng.uniform(-0.02, 0.02)
                for case in range(3):
                    baseline = rng.uniform(0.35, 0.65)
                    for index, setting in enumerate(SETTINGS):
                        gain = 0.06 if index == 1 else 0.01
                        if scenario == "null":
                            gain = 0
                        if scenario == "shift" and split == "test":
                            gain = -gain
                        candidate = baseline + SIGN * (gain + noise)
                        writer.writerow([split, f"{split}-{group}", case, setting, baseline, candidate])


def read_scores(path):
    samples = {"dev": {}, "test": {}}
    ownership = {}
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"Expected CSV columns {FIELDS}")
        for row in rows:
            split, group, case, setting = (row[k] for k in FIELDS[:4])
            if None in row or not all(row.values()) or split not in samples or setting not in SETTINGS:
                raise ValueError(f"Invalid record on line {rows.line_num}")
            if ownership.setdefault(group, split) != split:
                raise ValueError("A group occurs in both splits")
            base, value = float(row["baseline"]), float(row["candidate"])
            if not all(map(math.isfinite, (base, value))):
                raise ValueError("Scores must be finite")
            values = samples[split].setdefault((group, case), {"baseline": base})
            if setting in values or base != values["baseline"]:
                raise ValueError("Duplicate setting or changing baseline")
            values[setting] = value
    for records in samples.values():
        if len({key[0] for key in records}) < 2:
            raise ValueError("Each split needs at least two independent groups")
        if any(len(row) != len(SETTINGS) + 1 for row in records.values()):
            raise ValueError("Incomplete paired grid")
    return samples


def group_scores(records, setting):
    groups = defaultdict(list)
    for (group, _), row in sorted(records.items()):
        groups[group].append((row["baseline"], row[setting]))
    scores = []
    for pairs in groups.values():
        reference, candidate = zip(*pairs)
        scores.append((mean(reference), mean(candidate)))
    return scores


def evaluate(samples):
    dev = {}
    for setting in SETTINGS:
        pairs = group_scores(samples["dev"], setting)
        dev[setting] = mean(SIGN * (b - a) for a, b in pairs)
    chosen = max(dev, key=dev.get)
    pairs = group_scores(samples["test"], chosen)
    gains = [SIGN * (b - a) for a, b in pairs]
    rng = random.Random(42)
    draws = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(2000))
    observed = abs(sum(gains))
    extreme = 0
    for _ in range(4999):
        shuffled = sum(value * rng.choice((-1, 1)) for value in gains)
        if abs(shuffled) >= observed:
            extreme += 1
    return {
        "paired_p": (1 + extreme) / 5000,
        "development_gain": dev, "selected": chosen, "groups": len(pairs),
        "baseline": mean(a for a, _ in pairs), "candidate": mean(b for _, b in pairs),
        "gain": mean(gains), "lower": draws[49], "upper": draws[1949],
    }


def report(result):
    rows = []
    for setting, gain in result["development_gain"].items():
        rows.append(f"<tr><td>{html.escape(setting)}</td><td>{gain:.5g}</td></tr>")
    bound = max(abs(result["lower"]), abs(result["upper"]), abs(result["gain"]), 1e-12)

    def position(value):
        return 250 + 220 * value / bound

    return f"""<!doctype html><meta charset="utf-8"><title>Paired replay</title>
<style>body{{font:18px system-ui;max-width:760px;margin:6vh auto;padding:1rem}}
td,th{{padding:8px 18px;text-align:left}}svg{{max-width:100%}}</style>
<h1>{html.escape(PLAN['title'])}</h1>
<p>{html.escape(result['source'])} · {html.escape(PLAN['metric'])}</p>
<h2>Development</h2><table><tr><th>{html.escape(PLAN['parameter'])}</th>
<th>Gain</th></tr>{''.join(rows)}</table>
<h2>Held-out comparison</h2><p>Selected {html.escape(result['selected'])} · {result['groups']} groups</p>
<p>Baseline {result['baseline']:.5g} · Candidate {result['candidate']:.5g}</p>
<svg viewBox="0 0 500 82" width="500" role="img" aria-label="Gain and 95 percent interval">
<path d="M250 0V60" stroke="gray"/><path d="M{position(result['lower'])} 30H{position(result['upper'])}" stroke="teal" stroke-width="5"/>
<circle cx="{position(result['gain'])}" cy="30" r="7"/><text x="12" y="78">Worse</text>
<text x="244" y="78">0</text><text x="440" y="78">Better</text></svg>
<p>Gain {result['gain']:.5g} · 95% interval [{result['lower']:.5g}, {result['upper']:.5g}]</p>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores", type=Path)
    source.add_argument("--synthetic", choices=["signal", "null", "shift"])
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.scores
    if args.synthetic:
        path = args.out / "fixture.csv"
        fixture(path, args.synthetic)
    if path.stat().st_size > 5 * 1024 * 1024:
        parser.error("Use an aggregate table up to 5 MiB")
    result = evaluate(read_scores(path))
    result["source"] = f"Synthetic control · {args.synthetic}" if args.synthetic else "Supplied score table"
    result["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["plan"] = PLAN
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (args.out / "report.html").write_text(report(result))
    if args.wandb_offline:
        os.environ["WANDB_MODE"] = "offline"
        import wandb
        with wandb.init(project=PLAN["project"], mode="offline", dir=str(args.out.resolve()),
                        config={"setting": result["selected"], "source": result["source"]}) as run:
            run.log({k: v for k, v in result.items() if isinstance(v, (int, float))})


if __name__ == "__main__":
    main()
