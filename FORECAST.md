# Which earlier answer will move?

A changed period and a wrong fact both change token IDs. The trainer needs to distinguish them. The following CPU tests ask two separate questions.

1. Can we anticipate a change to a previously generated token path?
2. After a change, does the answer still pass the same question?

Both tests run offline on [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). The model files are verified against [model-lock.json](model-lock.json). The scripts use the existing tangent calculation. They do not fit a predictor to contributed records. All interventions are reversible and the scripts check that the parent gives the original replies again.

## Predict before changing the weight

For each earlier reply, follow its accepted tokens and stop decision. At each position compare the chosen token with its strongest competitors. Write the logit advantage over a competitor as $m$. For a proposed scalar change $d$ in block $b$, row $r$ and column $c$, estimate

$$
\widehat m = m + d \sum_s \frac{\partial m}{\partial z_{b,s,r}} x_{b,s,c}.
$$

Here $x$ is the down-projection input, $z$ is its output and $s$ ranges over the causal prefix. One backward pass gives factors that can score many sites. The code differentiates the closest rival when its gap is below 0.8 and the next rival when its gap is below 0.4. It leaves the other measured gaps constant. If the smallest forecast margin is zero or negative, flag that question for an early recheck.

The scripts write all predictions before running the probes, then generate each reply individually, without the answer, under the proposed weights. A different token or stop decision counts as movement. A separate local answer key grades the resulting reply. A new competitor, a different valid answer, a change of prefix or nonlinear effects can make the forecast wrong.

## Test A · Pressure on everyday answers

[Script](forecast_probe.py) · [Full observations](results/forecast.json)

Eight public questions passed before the experiment. We selected the two with the smallest starting leads. For each, in blocks 12, 20 and 23 we selected the weight with the largest absolute derivative at its weakest decision. Both questions selected the same site in blocks 12 and 23. We tried both BF16 directions at each of the four distinct sites with an absolute cap of 0.08. Each trial started from stock.

| Block, row, column | Changes decreasing the weight | Changes increasing the weight | Missed by forecast | False alarms | Answers graded wrong |
|---|---:|---:|---:|---:|---:|
| 12, 199, 1163 | 3 | 4 | 0 | 0 | 0 |
| 20, 120, 42 | 0 | 0 | 0 | 0 | 0 |
| 20, 120, 15 | 0 | 0 | 0 | 0 | 0 |
| 23, 827, 9 | 1 | 2 | 0 | 0 | 0 |

Across 64 repeated checks the rule identified all 10 token-path changes. Six involved a question that had not selected the tested site. All 54 unchanged paths stayed above the forecast boundary. Every observed change involved a leading space or a period. For instance, decreasing the block 12 weight changed “Blue” to “Blue.” Increasing the same weight changed “The Sun.” to “The Sun”.

There were zero incorrect replies here. This sample cannot assess sensitivity to factual errors. The selected coordinates and questions also cannot establish a ranking for whole blocks.

## Test B · Partial reversal of two learned weights

[Script](forecast_lesson.py) · [Full observations](results/forecast-lesson.json)

We recreated the [recorded lesson](results/lesson.json) in RAM. The five previously correct Duodenum questions all passed. We traced the five actual answer paths once, stored predictions, then moved either weight a fraction of the way toward stock. Both weights are in block 20, column 3535. The other weight stayed at its taught value. Each trial restarted from the same taught model. Fractions are nominal because values round to the BF16 grid.

| Row | Fraction reversed | Predicted to change | Actually changed | Graded wrong |
|---|---:|---|---|---|
| 766 | 25% | C | C | C |
| 766 | 50% | C | C | C |
| 766 | 75% | A, B, C | A, B, C | A, B, C |
| 766 | 100% | A, B, C | A, B, C | A, B, C |
| 121 | 25%, 50%, 75%, 100% | C in each trial | C in each trial | C in each trial |

- **A** asked where the common bile duct carries bile. It reverted to “Jejunum.”
- **B** asked which section bile enters. It reverted to “Pancreatic duct.”
- **C** asked for the first section just beyond the stomach. It reverted to “Jejunum” when either weight moved, even at 25%.
- **D** and **E** asked two other wordings of these ideas. Their answers held across all eight trials.

The forecast matched all 12 changed paths and all 28 unchanged paths. The 12 changes were 12 failures under the local answer key, concentrated in three questions. Contrast this with Test A, where all changes were harmless. No claim about a word's permanent location follows. In particular, D and E were already far ahead. The calculation treated their wide margins as constant, a shortcut that can miss a new rival.

### What to try with the directory

Use retrieved history to propose sites for the same checkpoint and tokenizer. Recompute the local slopes on the current model. Test the replies with the smallest estimated margins first, batch uncertain changes for meaning review, and keep the complete replay before acceptance. The pilot does not authorize skipping any safeguards.

For a fair future comparison, freeze the directory at a date. Use later lessons with unrelated concepts and separate runs for testing. Group repeated wordings of the same concept together. Compare block and edit-size baselines, the tangent rule alone, and the tangent rule plus history. Record missed losses, false alarms, reviewer work, time through final replay, and the number of previously correct answers ultimately held. Keep unresolved judgments separate. Count outcomes from uninstalled previews separately from those of installed edits. Sharing only successful changes biases estimates of risk.

## Reproduce

Follow the [CPU setup](README.md#run-the-local-trainer). Run from the project root with two new output paths. Both scripts require the original pinned model directory. They never write to it.

```sh
python -B forecast_probe.py MODEL_DIR runs/forecast.json
python -B forecast_lesson.py MODEL_DIR runs/forecast-lesson.json
python -B -m unittest tests.test_forecast
```

The two experiments use repeated examples and deliberately selected sites. The lesson was known in advance, including prior results for fully removing its edits. This is a retrospective sensitivity test. It gives no independent estimate of accuracy on future lessons, system speedup, or the value added by a learned database.
