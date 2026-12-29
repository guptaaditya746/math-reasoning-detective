# Remote execution guide

Everything below is for a future compute host. These files submit no jobs on checkout. Use Python 3.11+ and a new private output directory outside the checkout. The replay needs only the standard library unless offline W&B logging is requested.

## Input contract

Prepare a long CSV of aggregate scores from the [study design](README.md). Use this exact header.

```csv
split,group,case,setting,baseline,candidate
```

- Use `dev` or `test`. Assign each independent group to one split only. Use opaque IDs.
- Within a group, a case identifies a matched evaluation such as one seed. Include every [grid setting](study.json) exactly once per case. Copy its spelling exactly, including decimal points.
- Supply finite numeric scores in the study units. Repeat the same reference score for each setting. Use the upstream evaluator to derive scores from raw predictions.
- Predefine exclusions and timeout handling. Never silently omit a failed setting. For a strict one-shot holdout, lock the selection independently on development data before producing held-out scores. The replay assumes an already collected grid.

## Stage a small export

Use an existing approved file and its independently supplied SHA-256 digest. The optional HTTPS mode requires an explicit URL and `--allow-https`, rejects redirects and limits the response to 5 MiB. No dataset, credentials or model URL is bundled.

```bash
export RUN_ROOT=/absolute/private/study
mkdir -p "$RUN_ROOT"
python research/stage.py "$EXPORT_CSV" "$RUN_ROOT/scores.csv" --sha256 "$EXPECTED_SHA256"
```

## Check the analysis on a remote host

```bash
python research/replay.py --synthetic signal --out "$RUN_ROOT/signal"
python research/replay.py --synthetic null --out "$RUN_ROOT/null"
python research/replay.py --synthetic shift --out "$RUN_ROOT/shift"
```

These controls generate aggregate scores. Signal favours the middle setting, null removes the expected advantage and shift reverses it after selection. A single null run can still produce an apparent gain. Use multiple seeds in a separate calibration study before interpreting error rates.

## Slurm

Submit from the repository root with an activated remote environment. The default resources cover aggregate replay only.

```bash
sbatch research/job.sbatch replay --scores "$RUN_ROOT/scores.csv"
```

The optional `train` mode forwards a supplied command on a compute node. Prepare the trainer, data, environment and cached weights separately. Choose resources to match that trainer. Configure it to write to `STUDY_OUTPUT`. Example for an existing single-GPU trainer that reads that variable and accepts a config file:

```bash
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=04:00:00 research/job.sbatch train python "$TRAINER" --config "$CONFIG"
```

The wrapper sets Hugging Face and W&B offline flags. Inspect third-party commands for their own network behaviour. Cluster partition and account settings are site-specific.

## Read the report

Open `report.html` inside the job's report directory. It compares development settings and plots the held-out gain. Positive means the candidate improves the metric. The replay averages cases inside groups and weights groups equally. It resamples paired groups 2,000 times for a descriptive 95% percentile interval. The two-sided sign-flip p-value uses 4,999 draws and assumes independent, symmetric group differences under the null. Few groups, dependent folds or multiple endpoints require the original study's inference procedure.

`summary.json` stores the grid, input digest, selected setting and scores. If W&B is already installed on the remote host, append `--wandb-offline` to the replay command for local aggregate logging. The HTML dashboard works independently of W&B. Review all outputs before sharing.

[Study protocol](README.md) · [Draft results table](manuscript.md)
