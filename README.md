# ART Astra v2

**[Try Astra 2.5](https://thecrow.ai/art-astra-2-5/)** · [2.5 changes, measurements and limits](HOSTED-2.5.md) · [Stable 2.4](https://thecrow.ai/art-astra/)

The 2.5 page opens on your current lesson. For a direct start, choose **Short** answers and turn **Little stories first** off. Astra starts with your supplied practice and checks fresh wording when a repair calls for it. It can recover a search that reaches the candidate limit and optionally reuse work from unchanged blocks. The [numerical test](tests/test_column_25.py) replays a recorded subset of the BF16 calculation. This repository contains public research code and evidence. The signed-in trainer runs on The Crow.

[Focused retries in 2.5](HOSTED-2.5.md#focused-retries) compare single weights across different blocks when a short answer stays wrong. The [public practice record](results/focus-25.json) includes the exact changes, isolated misses and smaller combinations tested on a clean copy.

[Open the weight map on The Crow](https://thecrow.ai/art-astra-2-5/#weight-map) · [Updates and testing guide](CHANGELOG.md) · [How the solver works](METHOD.md)

**[Download the project ZIP](https://github.com/WebbEnterprises/art-astra/archive/refs/heads/astra-2.5.zip)**, extract it, and open `ART-Astra-v2.html` in a browser. The offline replay follows two recorded CPU lessons. Switch rounds to see what happened when four missed questions became practice. The replay works without Python, model weights or an account.

Astra is an experimental CPU trainer for short answers. It searches for small changes to individual model weights, checks earlier answers and asks fresh questions about the same concept. The [local trainer](#run-the-local-trainer) runs inference and collects new evidence. Edits stay in RAM. Only the JSON report is saved.

## Try shared repairs online

Open [ART Astra 2.4](https://thecrow.ai/art-astra/), sign in and choose **Short** and **Strategic**. Keep **Adapt practice after each repair** on for fresh wording checks. When two or more eligible openings for the same idea miss, **Latest shared repair** shows what one weight did. Select **Weight history** to inspect the paired replies. A return to individual repair means no shared change cleared the checks.

In one local comparison of the hosted repair code, one weight corrected three misses. Search and installation took 5.78 seconds, compared with 21.19 seconds for sequential repairs. Fresh wording scores were lower for the shared edit. [See the matched results, limits and test procedure](HOSTED-2.4.md).

## Fit several wordings of one fact

[See the five-question CPU experiment](PHRASING.md). One scalar fixed the three misses in a group of five duodenum questions. It preserved all eight earlier replies. The slower sequential repair did better on new wordings. The fibula group remained unresolved, so a shared adjustment is not always available within the tested limits.

Use `--shared-five` with the local classroom CLI to try five initial questions. Fresh practice still runs separately, and sharing stays off by default.

## Compare the same weight across runs

[Open a recorded comparison](https://thecrow.ai/art-astra/history/#overlap-example) or [find repeated coordinates in your directory](https://thecrow.ai/art-astra/history/#recurrences) after signing in. Select a weight on the map to see its questions, changes and review decisions. A single edit can affect several replies. Separate runs can also select the same weight.

In the recorded example, block 20, row 766, column 3535 changed two answers in each of two runs. Both used the same questions and starting checkpoint. For evidence of a different effect, compare other questions, starting weights and edit directions. Use [the grouped event format](TOKEN-API.md#grouped-edits-for-dottie-and-other-trainers) to contribute from another trainer. Sharing is optional and starts off.

## Search by word

Open [Word history](https://thecrow.ai/art-astra/history/#example) on The Crow. Search by the old word, new word and surrounding question. Pick a match to see full outputs, changed pieces, grade and weight location. The chart separates changed answers from confirmed losses. The example uses [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17).

[Agent API and sharing guide](TOKEN-API.md) · [Manage agent keys](https://thecrow.ai/art-astra/history/#keys). Local sharing starts off. Use an individual ingest key for each contributor and only share authorized practice material. A search key can read private questions and answers across the full directory.

## Explore the weight map

Sign in to [The Crow](https://thecrow.ai/art-astra/#weight-map) or open the standalone replay from the ZIP above. In the recorded example, select block **20** and look for **row 121, column 3535**. The flat index within its matrix is `121 × 3584 + 3535 = 437199`.

- **3D stack** shows one down-projection matrix per decoder block. The example has 24 blocks, 1,024 rows and 3,584 columns, all indexed from zero. The display scales each axis independently. Drag to rotate or use the arrow controls.
- **Matrix** shows the selected block. Pick a marker or use the list, then choose **Zoom in** or **Copy coordinates**. A candidate is a proposal. An applied point records a write in RAM. Multiple writes can revisit one coordinate.
- **Find edits by word** searches measured reply pairs. Try `duodenum` with **Added** or `jejunum` with **Removed**. Select a result to inspect its entire group of weights. The offline replay searches checks through the selected event.

The hosted trainer keeps up to 32 recent writes on the live map. Inspecting a point holds the view while training continues. Choose **Return to latest** to follow it again. Word search covers the selected run’s recorded observations, with one word of up to 64 characters, 12 matches per page and **Index more** for longer histories. Missing observations and older runs can leave gaps. A match links an observed reply change to a repair group. It cannot establish which weight caused a word to appear.

## What happens after a miss

1. **Locate the difficulty.** Compare possible token sequences for the answer and measure where a rival is winning. The reference model has 24 blocks. Astra checks the down projection in each block.
2. **Try one weight.** Estimate the smallest allowed BF16 change that closes the gap. When similar changes compete, favor the one expected to disturb earlier answers less. Test it on the model.
3. **Measure again.** After a partial step, retest the new bottleneck. The next weight can be in the same block or a different one. Test smaller subsets of a working edit. Five weights per search is the default limit.
4. **Recheck prior answers.** Replay protected questions and generate answers again after each accepted group. Give any loss first priority. An exhausted search or a question still unresolved after two repair attempts sends the lesson to review.
5. **Ask a fresh question.** An unaided success on the first new wording completes practice. If it misses, teach that wording and require three consecutive successes on different fresh questions. A miss resets the streak. A correction earns no streak credit.
6. **Freeze and score.** Recheck every presented question before opening the audit for scoring. The continuation demo retires missed audit questions before teaching them and uses a separate next audit.

## Forecast a change before touching a weight

[Two reproducible CPU experiments](FORECAST.md) separated changes to the generated text from changes that lost the answer. In 64 everyday checks the rule identified 10 changes, all harmless. In 40 checks partially reversing previously taught edits it identified 12 changes, all graded wrong. These are repeated questions on deliberately selected sites. The rule uses the current model’s gradients. The contribution of historical data remains untested.

## Evidence on Qwen3.5-0.8B

The experiments below address one concept on one starting model. The one-weight search and the full teaching rounds have different goals.

| Run | Observed outcome |
|---|---|
| [One-weight recovery](results/recovery.json) | Both opening questions passed using one scalar at block 19, row 115, column 0. The search generated 255 proposals at 127 sites before checking for the known value. All 8 protected, 3 monitored and 26 additional answers held. |
| [First lesson, fixed two-success rule](results/lesson.json) | 14/14 presented questions passed. The first audit scored 4/8. Two weights changed in block 20. |
| [Cold check of those two weights](results/cold.json) | Stock scored 0/8 on the first audit, either change alone scored 2/8 and both scored 4/8. All 22 recorded replies matched, including tokens and stops. |
| [Adaptive rerun from stock](results/adaptive.json) | The first new wording failed. After repair, the next three passed unaided. The final check was 15/15 with the same two changes and 4/8 audit score. |
| [Continuation of the 14-question run](results/graduate.json) | Four retired misses and four fresh follow-ups joined the original 14. All 22 passed. Six writes from stock left five net changes across blocks 12 and 20. |

**Did the second round improve understanding?** On the [same eight second-round questions](results/round-cold.json), strict scores rose from 3/8 on stock to 4/8 after the first lesson and 5/8 after reinforcement. By [manual review of meaning](REVIEW.md), both taught states scored 6/8. One answer improved and another regressed. The local grader requires a clean stop and a match after normalizing case, spacing and final punctuation. The manual review was separate and had one reader.

These public questions are development examples. Use fresh material for independent evaluations. No whole-curriculum accuracy or end-to-end 10× speed gain has been established.

### Comparing block 23 with earlier blocks

In a [six-preview experiment](results/block-risk.json), both block 23 and block 20 repaired the same second question when ranked for that question alone. Each preview changed one weight by almost 0.08 in magnitude on the same starting model. Block 20 also repaired the first wording. Block 23 left it incorrect. **All eight earlier replies stayed unchanged in every preview.**

The [comparison table](CHANGELOG.md#paired-block-comparison) shows how far the earlier answers moved toward or away from their nearest rivals even when their text stayed the same. One concept and eight checks cannot establish that any block is generally safer.

## Run the local trainer

Run commands from the extracted project directory. To check the [file hashes](SHA256SUMS) and historical one-weight evidence without a model or installed dependencies, use Python 3.12.

```sh
python -B reproduce.py --check
```

The [reference CPU environment](results/machine.json) used Linux and four PyTorch threads. The learner loads FP32 values from a BF16 parent and requires edits on the BF16 grid. On Linux it creates a temporary scratch file in the working directory.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -c linux-cpu-constraints.txt
python -B -m unittest discover -s tests -v
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Exact wheel availability may vary by platform.

The model is a separate download. Replace `MODEL_DIR` throughout with the path to the unpacked [pinned checkpoint](model-lock.json). To download into an empty folder and run the one-weight recovery control, use `python -B reproduce.py MODEL_DIR --fetch`. For an existing model, omit `--fetch`. This control verifies the model files and writes `rerun/recovery.json`. Use `--out` with a fresh JSON filename for another run.

```sh
python -B studio.py --model MODEL_DIR --lesson examples/lesson.json --port 8765
```

Open [Studio on this computer](http://127.0.0.1:8765/). One job owns the model at a time. Pause and stop take effect at event boundaries. A new job reloads the starting model. Completed reports in `runs/` include questions, answers and edits. Keep private reports local.

## Reproduce the experiments

To repeat the [block comparison](block_risk_probe.py), use the pinned parent from the setup instructions and a new output path. The script verifies the checkpoint, ranks candidates without using the eight earlier answers, generates both target replies and all eight checks individually, and restores the parent after each preview.

```sh
python -B block_risk_probe.py MODEL_DIR runs/block-risk.json
```

In the JSON, objective `[0, 1]` ranks for both questions and `[1]` ranks for the second alone. Compare generated replies and lead changes with the [saved result](results/block-risk.json). Timing varies by machine.

Choose unused output paths outside the model folder. Start a fresh process for each command. The default rule is adaptive. The recorded continuation requires the earlier 14-question run with `--streak 2` and the same four missed questions.

```sh
python -B classroom.py MODEL_DIR examples/lesson.json runs/adaptive.json
python -B classroom.py MODEL_DIR examples/lesson.json runs/fixed-two.json --streak 2
python -B cold.py MODEL_DIR examples/lesson.json runs/fixed-two.json runs/cold.json
python -B graduate.py MODEL_DIR examples/lesson.json runs/fixed-two.json runs/round2.json --seconds 600
python -B cold_round.py MODEL_DIR runs/fixed-two.json runs/round2.json runs/round2-cold.json
```

To check the recorded continuation independently of a fresh search, replay its two stored reports. The other two commands time batched decoding and check cached replay against independent decoding.

```sh
python -B cold_round.py MODEL_DIR results/lesson.json results/graduate.json runs/recorded-cold.json
python -B exam.py MODEL_DIR runs/exam.json
python -B verify_replay.py MODEL_DIR runs/replay.json
```

## Teach another concept

Copy [examples/lesson.json](examples/lesson.json) and point Studio or `classroom.py` at your copy. Give each concept a name, one short answer, one to four opening questions, separately keyed contrast questions and enough fresh practice for a reset. Include known correct answers in `protect`. A missed protection at baseline stops the lesson for review. Keep the audit separate and check for near duplicates by hand. The parser rejects repeated normalized questions. The generic local runner uses the wording you supply. The continuation script is specific to the four recorded misses.

Read about [weight selection](METHOD.md), [protecting answers](PROTECTION.md), [replay in RAM](RETENTION.md) and [sources and licensing](SOURCES.md). The included Dot and Duet components retain their Apache-2.0 notices. No license has been specified for the new Astra code.
