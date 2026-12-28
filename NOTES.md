# Interview notes: Math Reasoning Detective

Plain-language notes for revision. Every number is from [results/](results/README.md), unless the text says otherwise.
Anything on **made-up data** is labelled so.

## 1. The project in five sentences

1. Language models sometimes solve a maths problem and then fail when only the wording changes.
2. We asked if one cheap forward pass (reading the problem, writing no answer) already shows which problems are fragile.
3. We trained a small linear model, a *probe*, on the hidden states of four open models, with 80 public labels on 36 problems.
4. The result is negative: AUC 0.641, 95% interval 0.42 to 0.84, p = 0.144, and the rule fixed in advance was p < 0.05.
5. The lasting value is the method: how to test honestly when data is small, grouped, and easy to over-read.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A[36 maths problems] --> B[Reader model<br/>one forward pass]
    B --> C[Hidden state<br/>at layer 16]
    L[80 public labels<br/>robust or not] --> D
    C --> D[Ridge probe<br/>grouped folds]
    D --> E[AUC 0.641]
    E --> F{Better than<br/>shuffled data?}
    F -- "no, p = 0.144" --> G[Negative result]
```

- **Label:** `max_drop` is the model's largest fall in accuracy over the rewrites. At most 0.10 is robust, at least 0.25 is not
  robust, in between has no label. 74% of the 80 labelled rows are robust.
- **Row:** one model, one reasoning effort, one problem. So several rows share a problem.
- **Reader:** one fixed model (Qwen3.5-4B) reads every problem. Its hidden state describes the *problem*, not the model being judged.

## 3. Key ideas, one picture each

### 3a. AUC

Take one robust and one fragile problem at random. AUC is the chance that the probe ranks the robust one higher.

```mermaid
flowchart LR
    A[Pick one robust and<br/>one fragile row] --> B{Robust one<br/>scored higher?}
    B -- yes --> C[1 point]
    B -- tie --> D[half a point]
    B -- no --> E[0 points]
    C --> F[AUC = average<br/>over all pairs]
    D --> F
    E --> F
```

- 0.5 is a coin flip, 1.0 is perfect.
- Why not accuracy? With 74% robust rows, always saying "robust" is already 74% accurate. Its AUC is 0.5.

### 3b. Grouped folds

Rows of the same problem are nearly copies: same text, same hidden state, similar labels. If one is in training and its
twin in the test, the probe can remember the problem instead of learning a rule.

```mermaid
flowchart TB
    subgraph W[Wrong: split rows]
        A1[Problem 7, model A<br/>training] -.leak.-> A2[Problem 7, model B<br/>test]
    end
    subgraph R[Right: split problems]
        B1[Problem 7<br/>all rows in training]
        B2[Problem 9<br/>all rows in the test]
    end
```

We use 6 folds, repeated 5 times. The ridge penalty is chosen by inner folds, inside the training part only.

### 3c. Cluster bootstrap

How sure are we about 0.641? Draw 36 problems again, with replacement, and recompute the AUC, 2,000 times.
The middle 95% of the values is the interval.

```mermaid
flowchart LR
    A[36 problems] --> B[Draw 36 with<br/>replacement]
    B --> C[Take all rows<br/>of each one]
    C --> D[AUC]
    D -- repeat 2,000 times --> B
    D --> E[Middle 95%:<br/>0.42 to 0.84]
```

- We draw problems, not rows, because rows of one problem are not independent. Drawing rows would pretend we have more data.
- **Limit:** the probe is not trained again for each draw, so training luck is not in the interval.

### 3d. Permutation null

"Is 0.641 good?" has no answer until you know what *nothing* scores. So break the link on purpose and run the whole pipeline again.

```mermaid
flowchart LR
    A[Give each problem the<br/>hidden state of another one] --> B[Run the full<br/>pipeline again]
    B -- 200 times --> C[200 AUCs with<br/>nothing to find]
    C --> D{How many reach<br/>0.641?}
    D --> E["p = 0.144"]
```

- For the headline, the shuffled runs average **0.47**, not 0.50, and 5% of them are above **0.70**.
- So only an AUC above about 0.70 could have passed. This test can see a strong signal, not a weak one.
- Why below 0.5? Hold out a robust row and the training data has slightly fewer robust rows, so the score of that row drops.
  This pushes labels and scores in opposite directions. The extreme case: model and effort alone score **0.32**.

### 3e. Why the row shuffle was wrong

The easy shuffle mixes the labels row by row. But the labels of one problem move together. Mixing rows destroys that,
the shuffled scores spread too little, and noise looks special.

```mermaid
flowchart TB
    A["Real labels: problem 1 = R R R, problem 2 = F F"]
    A --> B["Shuffle rows: 1 = R F R, 2 = R F<br/>groups destroyed"]
    A --> C["Shuffle problems: 1 = R R R, 2 = F F<br/>labels stay, features swap"]
    B --> D[Null too narrow:<br/>false alarms]
    C --> E[Fair null]
```

We checked it on 300 **made-up** noise studies (`scripts/null_calibration.py`), where every alarm is false:

![False alarms of the two shuffles](docs/figures/null_calibration.png)

| Shuffle | False alarms (should be 5%) | 95% interval |
|---|---:|---|
| Rows | 10.7% | 7.2% to 14.2% |
| Whole problems | 5.3% | 2.8% to 7.9% |

### 3f. The best-of-many-layers trap

A network has many layers, and each gives an AUC. If you look at all of them and report the best, you report luck.

![Made-up data: best of 36 layers](docs/figures/demo.png)

**Made-up data, nothing to find** (`scripts/demo.py`): the layer fixed in advance gets 0.60 (p = 0.09). The best of 36 gets 0.69 and looks
significant (p = 0.04) if you test it as the only layer. Tested fairly, best of 36 against best of 36, p = 0.66.
Over 20 more noise studies the best layer averages 0.75.

- **In the real run:** the best layer has AUC 0.80. It is layer 4 of 32 in Olmo-3-7B, and the best of 128 layers over four models.
- **We never ran the fair best-of-all test on the real features.** So we do not say "0.80 is proven luck". We say "0.80 is not evidence".
- **The same code gives slightly different numbers on another CPU.** On an old CPU type one of the 36 layers moved by 0.066, because two penalties were
  almost tied and rounding tipped the choice. The two reported layers moved by less than 0.001. GitHub's check found this, my machine did not.
- In the made-up data the layers are independent. Real neighbouring layers are alike, so the real effect may be smaller.

### 3g. Pre-registration

Write down the one test and its pass mark *before* the numbers exist.

```mermaid
flowchart LR
    A["11 Dec, 02:15 UTC<br/>Rule committed: layer 16,<br/>p below 0.05"] --> B["11 Dec, evening<br/>GPU run"]
    B --> C["p = 0.144"]
    C --> D[Verdict: did not work]
    B --> E[All other results] --> F[Exploratory: ideas<br/>for a next study]
```

The rule is in commit `268db62` (`scripts/run_probe.py`), so anyone can check the order. It is our own rule in git, not an outside registry.

## 4. Results

![Probe results by layer and by feature set](docs/figures/probe_layers.png)

| Feature set | AUC | 95% interval | Null mean | Null 95th | p |
|---|---:|---|---:|---:|---:|
| **Headline: layer 16 + model/effort** | **0.641** | 0.42 to 0.84 | 0.47 | 0.70 | **0.144** |
| Layer 16 alone | 0.647 | 0.43 to 0.85 | 0.48 | 0.71 | 0.154 |
| Layer 16 + model/effort, predict `max_drop` | 0.691 | 0.49 to 0.86 | 0.44 | 0.68 | 0.050 |
| Surprisal and entropy + model/effort | 0.637 | 0.41 to 0.86 | 0.42 | 0.66 | 0.070 |
| Model/effort + text length | 0.498 | 0.28 to 0.74 | 0.38 | 0.61 | 0.169 |
| Model/effort only | 0.322 | 0.23 to 0.44 | 0.44 | 0.59 | 0.856 |

All 11 sets are in [report.md](results/run-20261211-201417/report.md).

- **The headline failed.** It is not proof that no signal exists: the interval reaches 0.84.
- **p = 0.050 is not a success.** It is one of 11 tests. With 11 tries on pure noise, one p-value near 0.05 is no surprise.
- **A trap in our own report:** the headline beats "model/effort only" by 0.10 to 0.53 (95% interval). That sounds like a win, but the
  comparison model sits at 0.32, far below a coin flip. Beating a broken baseline proves nothing. The permutation test is the fair one.
- **Cheap to compute:** 0.07 to 0.16 seconds per problem on an H100. Labels are the likely limit, not compute.

### Two follow-up tests (CPU, public labels)

![Follow-up tests](docs/figures/followups.png)

| Question | Result | 98.33% interval | Verdict |
|---|---|---|---|
| Is fragility shared between models? Compared with text length | AUC 0.97 against 0.48, gain +0.48 | -0.50 to +0.95 | failed |
| Is high effort more robust than medium? | +0.028 smaller drop, p = 0.12, 13 problems | -0.017 to +0.080 | failed |

The first is the most interesting lead: its permutation p is 0.0001. But only 15 problems carry the comparison, and the rule
asked for both a small p *and* an interval above zero. We keep it as an idea for a next study, not as a finding.

### What did not work

| Idea | What happened | Lesson |
|---|---|---|
| Ask the model many times and compare answers | At most 1 of 8 smoke problems got a real score in time ([ideas log](docs/ideas-log.md)) | Long reasoning does not fit a one-hour limit |
| Read robustness from one layer | p = 0.144 | 80 labels can only reveal a strong signal |
| Pick the best layer | 0.80, not testable afterwards | Choose before looking |
| Shuffle rows for the null | Twice the allowed false alarms | Shuffle the unit that is independent |
| Reasoning-length probe (run 3) | Built and tested, **never run** on real data | We report no number for it |

## 5. Limits

- One GPU run, 80 labelled rows, 36 problems, and only 21 of the rows are not robust.
- Our own scoring on public training data. Not an official competition score.
- The labels are noisy too: another team reports that about 25% of labels flipped when they repeated the measurement
  ([research note](docs/research/2026-12-12-aimo-robustness.md), not checked by us).
- The answer-agreement rule was never scored on the official labels here. It measures "stable", not "correct".
- **Random answers pass it.** The score is self-agreement × share of changed answers. Four different original answers give at most 0.25, below the limit of 0.5, so the verdict is "robust".
- The automatic rewrites change symbols only inside formulas. A person must check them before use.

## 6. Interview questions

Answer out loud in under 90 seconds first. Then open the model answer.

**1. What did you build, and what came out?**
<details><summary>Model answer</summary>

I tested whether a language model's hidden state, from just reading a maths problem, predicts if its answer survives rewording. I built feature extraction, a linear probe, grouped cross-validation, and a permutation test. The answer was negative: AUC 0.641 with p = 0.144, against a pass mark of 0.05 set before the run. I also found two ways my own evaluation could have fooled me, and fixed them.

</details>

**2. The AUC is 0.64. Why do you call that a failure?**
<details><summary>Model answer</summary>

Because features with nothing in them reach that score about one time in seven in the same pipeline. The interval goes from 0.42 to 0.84, so it includes a coin flip. A number is only good compared with what chance gives, and here 5% of the shuffled runs were above 0.70.

</details>

**3. Does this prove that robustness cannot be read from hidden states?**
<details><summary>Model answer</summary>

No. It shows that I could not detect it with 80 labels. Only an AUC above about 0.70 would have passed, so a weak but real signal would be missed. "No evidence for" is not "evidence against".

</details>

**4. Why did you split by problem and not by row?**
<details><summary>Model answer</summary>

The same problem appears in several rows, once per model and effort. With the reader features those rows have the same hidden state. If one is in training and one in the test, the probe can recognise the problem. In real use the problems are new, so the test must also use new problems.

</details>

**5. Explain a p-value from a permutation test to a non-expert.**
<details><summary>Model answer</summary>

I break the link between problem and features by mixing them up, then run everything again, 200 times. Now I know what luck looks like. The p-value is the share of these lucky runs that score at least as well as my real one. 0.144 means luck does it about 14% of the time.

</details>

**6. What was wrong with shuffling the labels row by row?**
<details><summary>Model answer</summary>

Labels of one problem are similar. Shuffling rows destroys that, so the shuffled data looks like 80 independent rows, when I really have about 36 independent problems. The null becomes too narrow. On 300 noise studies it raised 10.7% false alarms instead of 5%. Swapping features between whole problems gave 5.3%.

</details>

**7. A colleague shows you a layer with AUC 0.80. What do you ask?**
<details><summary>Model answer</summary>

How many layers did you look at, and did you choose this one before? If it is the best of many, I compare it with the best of many on shuffled data. In my demo on pure noise the best of 36 layers averages 0.75. In our real run the 0.80 is the best of 128 layers over four models, so I treat it as an idea to test on new data.

</details>

**8. How can a model score an AUC of 0.32? Could you flip it and get 0.68?**
<details><summary>Model answer</summary>

It comes from pooling small folds. If I hold out a robust row, the training data has slightly fewer robust rows for that model type, so its predicted rate goes down. Labels and scores then move in opposite directions. Flipping would only exploit this artefact of the split. It would not help on new data. The right step is to compare with a null from the same pipeline.

</details>

**9. Why a linear probe and not a neural network?**
<details><summary>Model answer</summary>

There are 2,560 features and 80 labels. A flexible model would memorise the training rows. Ridge regression with a strong penalty is about the most I can afford. Also, a linear probe answers a cleaner question: is the information there in a simple form?

</details>

**10. How do you fit ridge with more features than rows?**
<details><summary>Model answer</summary>

The penalty makes the solution unique. I use the dual form: instead of a 2,560 by 2,560 matrix I work with the matrix of similarities between rows, which is at most 80 by 80. One eigendecomposition of it gives the solution for every penalty at once, which makes the nested choice of the penalty cheap.

</details>

**11. Why did you put seven metadata columns next to 2,560 hidden columns with a weight?**
<details><summary>Model answer</summary>

Ridge punishes all columns in the same way, so seven columns would drown among 2,560. I scale each block to the same total variance, so model and effort can still matter. It is a design choice made before the run.

</details>

**12. One result had p = 0.050. Why not report it as a success?**
<details><summary>Model answer</summary>

It was not the test I had fixed in advance, and it is one of 11. If I test 11 useless ideas, there is a good chance that one lands near 0.05. A Bonferroni correction needs about 0.005 here. It is a good candidate for the headline of the next study, on new labels.

</details>

**13. Why not simply ask the model several times and compare the answers?**
<details><summary>Model answer</summary>

I built that first. It needs many long answers per problem, and the whole test set had to finish in one hour. In a smoke run at most 1 of 8 problems got a real score, the rest a default. It also has a blind spot: a model that is always wrong in the same way looks perfectly robust.

</details>

**14. What would you do with more time or money?**
<details><summary>Model answer</summary>

Get more labels, not a bigger model. I would create my own: take open problems with rewrites that keep the answer, sample each version many times, and measure the drop. Then fix one test, predicting the drop directly, and use the 80 official labels once, at the end. I would also include text length as a baseline to beat.

</details>

**15. How do you know your evaluation code is right?**
<details><summary>Model answer</summary>

I test it where I know the truth. On planted signals it must say yes, on noise it must say no, and the false alarm rate should be near 5%. There is also a test that a feature which only identifies the problem gives nothing under grouped folds. CI runs these tests on two Python versions, with a small false-alarm check of 6 noise studies; I ran the full check with 300 studies separately.

</details>

**16. Tell me about a bug you found.**
<details><summary>Model answer</summary>

The rewriter that renames symbols decided formula by formula. With "$ax = 6$ and $x > 1$" it left x in the first formula and renamed it in the second, so the problem changed. The fix decides once for all formulas, and skips a rename that is not safe everywhere. A test covers it. It did not affect the probe result, which does not use rewrites.

</details>

**17. A model answers at random. What does your answer-agreement rule say?**
<details><summary>Model answer</summary>

It says "robust", and that is wrong. The score is self-agreement times the share of changed answers. With four different original answers, self-agreement is only 0.25, so the score stays below the limit of 0.5 even if every rewording changes the answer. I would first require that the model gives the same answer in most of the original tries. Otherwise the verdict should be "cannot tell".

</details>

## 7. The 60-second pitch

> "Language models can solve a maths problem and then fail when you only change the wording. I wanted to know if you can see that coming
> from one cheap forward pass. I took hidden states from open models and trained a small linear probe on 80 public labels.
> The best layer had an AUC of 0.80, which looks great. But I had fixed one layer and one pass mark before the run, and that test
> gave 0.64 with p = 0.14. So the honest answer is: not shown.
> The part I am proud of is the checking. I found that a common way to shuffle the labels raises twice as many false alarms as it should,
> because rows of the same problem are not independent. And I built a one-minute demo where the best of 36 layers of pure noise looks significant.
> What I take with me: decide the test first, split by the real unit, and know what luck scores before you celebrate."

## 8. CV bullet points

- Tested whether LLM hidden states predict robustness of maths answers to rewording (4 open models, 36 problems, 80 labels); reported a negative
  result (AUC 0.64, p = 0.14) against a success rule fixed before the run.
- Built a leakage-safe evaluation in NumPy: grouped cross-validation with nested tuning, cluster bootstrap intervals and problem-level permutation tests.
- Showed by simulation that shuffling labels by row doubles the false alarm rate (10.7% against 5.3% for problem-level shuffling, 300 noise studies).
- Packaged it as a tested Python project with CI, and a one-minute CPU demo of the "best of many layers" selection trap.

Do not claim: a competition rank, a working robustness detector, or any result of run 3.

## 9. Code to explain line by line

| Function | File | Be ready to explain |
|---|---|---|
| `auc` | `src/math_reasoning_detective/probe.py` | Ranks instead of comparing all pairs, and how ties are shared |
| `grouped_folds` | same | Why the largest groups are placed first |
| `ridge_scores_multi` | same | Standardise on training rows only; the row-by-row matrix; one decomposition for all penalties |
| `cluster_bootstrap_auc` | same | Drawing problems, not rows |
| `permute_problem_columns` | same | What moves (features) and what stays (labels, model, effort) |
| `cross_validated_scores` | same | Where the inner choice of the penalty happens |
| `run` | `scripts/demo.py` | `null[:, best]` against `null.max(axis=1)`: the whole lesson in one line |
| `score_problem` | `src/math_reasoning_detective/h22_rule.py` | Why "cut off" is not "wrong", and why "stable" is not "correct" |

**Reading order:** the README example, then `scripts/demo.py`, then `probe.py`, then section 6 out loud.
