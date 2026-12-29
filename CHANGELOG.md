# ART Astra updates

## 2026-12-28 · Astra 2.5 · Focused retries across blocks

- A repeated miss in a short, strategic, one-at-a-time lesson gets a focused search before the trainer moves on. Astra measures the remaining gap again after each tentative change. It can try one weight each in up to three different blocks.
- The active panel lists blocks tested and the selected path. A stalled eligible repair keeps its question for Resume. Earlier answers, independent rechecks and the simpler-question step still apply.
- Rechecking a reinforcement question updates its original row. A previously saved duplicate can disappear only after a later pass with matching protected evidence. A retry cannot count as a first-time success.
- In seven isolated practice misses, five passed on the first focused sweep and one more on the second. One stayed unresolved. All eight controls held after every run. The working pair and triple each failed on every smaller nonempty subset at those recorded values.

[Method and limits](HOSTED-2.5.md#focused-retries) · [Recorded measurements](results/focus-25.json) · [Evidence checks](tests/test_focused_25.py)

## 2026-12-28 · Astra 2.5 · Start with the training questions

- New short-answer lessons with **Little stories first** off use the chapter’s own practice. Astra skips the old step of filling each idea to twelve questions before the first turn. Previously prepared lessons keep their queues.
- Grading can look ahead up to three supplied questions from the same idea. A repair can still trigger fresh practice. The separate sealed exam keeps its normal checks.
- Green marks show right answers and dark green marks show repaired answers. Select an answered mark for its history. The strip wraps to fit small screens and keeps the first questions visible in lessons longer than 400.
- The block chart and 3D or matrix view sit below the scorecard. Model dimensions enable exploration. Actual searches supply counts and coordinates.

[How the opening works and what was tested](HOSTED-2.5.md#starting-from-supplied-questions)

## 2026-12-28 · Astra 2.5 · Lesson progress first

[Open 2.5](https://thecrow.ai/art-astra-2-5/) · [Results and testing guide](HOSTED-2.5.md) · [2.4 comparison](https://thecrow.ai/art-astra/)

- The dashboard opens on the current lesson and scorecard. The map, recent search and diagnostics appear below. The sample run has been removed from 2.5.
- A bounded same-column fallback uses an existing trace when the all-block shortlist fills after a confirmed protection loss. Both changes are still checked together and separately.
- Optional reuse of unchanged blocks accelerates repeat target checks on supported CPU models. It starts off. Time the entire lesson separately.
- Confirmed misses survive a pause during review. End-of-chapter proof reuse now checks exact block contents and protected coverage.
- The public numerical fixture and three tests reproduce selected BF16 endpoints from the new solver. One stress case succeeded twice. The shared fibula case still needed individual teaching.

## 2026-12-28 · Astra 2.4 · Shared repairs on The Crow

[Try Astra](https://thecrow.ai/art-astra/) · [Read the paired test](HOSTED-2.4.md)

- Short, Strategic lessons now try one weight for two to four compatible practice misses. The search respects correct answers and relevant contrasts. When the cheap interval check rules out the more expensive linear search, the trainer moves straight to individual repairs.
- A candidate that narrowly misses or moves a protected answer can get a finer check at the same location. Two extra sizes are allowed across the search. Every preview has to pass the target and protection checks. Each accepted edit gets a separate unaided grade per question.
- The live panel shows confirmed fixes, additional sizes tested, previously seen coordinates and a link to the weight history. Rejected proposals earn no research observation. Adaptive reinforcement, stories, reviewer decisions and independent exams remain separate.
- In a local test of the hosted solver, a shared weight took 5.78 seconds versus four weights in 21.19 seconds for sequential repair. Fresh questions scored 3/6 versus 5/6. On a second concept the shared search made no change. The speed result covers one repair example only.

## 2026-12-28 · Five-wording CPU experiment

[Read the measured comparison and rerun it](PHRASING.md). This opt-in local experiment leaves the online trainer and default classroom settings intact.

- Added `classroom.py --shared-five` to trace ten answer paths at once and combine per-question BF16 ranges without enumerating their Cartesian product. The existing protection, reinforcement and audit stages remain in place.
- Added a separate one-backward-sweep experiment that verifies partial gains, protects previously correct contrast questions and recalculates after a touch. In the duodenum case the screen found the same location and verified it in 21.22 seconds overall. In the fibula case it predicted three gains, saw one, and detected a loss on a related question.
- On one duodenum set, fitting the first four and rechecking the fifth used one weight in 21.78 seconds. Fitting all five selected the same weight in 33.11 seconds. Sequential repair used four in 83.23 seconds and answered more fresh questions correctly. Neither full-group search solved the fibula set in two touches. Wider gradient batches alone saved about 1.5% across four comparisons, within timing variation.

## 2026-12-28 · Astra 2.3 · Coordinate history

[Compare two recorded runs](https://thecrow.ai/art-astra/history/#overlap-example) · [Find repeated coordinates](https://thecrow.ai/art-astra/history/#recurrences) · [Connect another trainer](TOKEN-API.md#grouped-edits-for-dottie-and-other-trainers)

- Select a point to see the original question, both replies, token details, stop decisions, grade and review. Filter by word, context, checkpoint, version, direction or outcome. The directory distinguishes architecture, tensor, matrix shape and position. Each checkpoint and tokenizer has its own group.
- Count edits and observations separately. An accepted scalar has a stable edit ID. Each measured question and role has a distinct event ID. The client reuses captured outputs and local checks. It makes no extra model or reviewer calls for the directory.
- New grouped submissions include exact BF16 endpoints and signed delta, the two resident revisions, and the count of additional protected replies that held. Unknown grades remain pending. Earlier submissions without a reliable edit identity remain searchable and are excluded from recurrence counts.
- The [fixed](results/lesson.json) and [adaptive](results/adaptive.json) reports show the same adjustment at block 20, row 766, column 3535. Two questions changed in each run. The starting checkpoint, questions and direction match, so this example demonstrates repeat selection under similar conditions. A new local CPU replay recovered three changes from two scalar repairs and zero changed paths over 9 + 11 checks. Some checks repeat across repairs.
- The hosted comparison reconstructs IDs and RAM order from the two reports. Wall-clock timestamps were unavailable. These examples are separate from the live directory. A synthetic two-checkpoint test checked separation and pagination. Neither test establishes a permanent association between one weight and a particular meaning.


## 2026-12-28 · Forecasting changes before a write

[Read the experiments and repeat them](FORECAST.md). Before any probe, two scripts record which protected token paths should move. One tests both directions at four sites. The second tests how far two learned weights can move back toward stock before particular wordings fail. Both restore and recheck their starting states. This research code is separate from the hosted training loop.

## 2026-12-28 · Astra 2.2 · Single-weight history and protection checks

[Open the recorded example](https://thecrow.ai/art-astra/history/#example) after signing in, or open the offline replay and select **Word change history**. Try **Jejunum** → **Duodenum**, then add **stomach**. The recorded result opens block 20, row 121, column 3535. The complete word spans three tokens. The interface shows the word first and keeps the generated IDs under **Token details**.

### What the tools measure

- Each new entry needs two measured generations on the same question separated by one scalar edit. Missing before states and multi-weight groups stay outside this index. Historical reports without both streams cannot supply this evidence.
- The [recorded example](results/token-example.json) uses three public practice replies from two repairs on the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). It is separate from contributed data. A new local CPU replay through the hosted capture code recovered all three transitions, with zero changed paths across 9 + 11 checks of earlier replies. Overlapping checks are counted twice.
- The hosted trainer records candidate checks by starting model, tokenizer, tensor, position and direction. It includes trials that were never installed. Path changes, confirmed wrong answers and outstanding decisions are separate. Multiple exposures to the same question count as repeated measurements.
- The local classroom keeps per-run observations. **Share training data** starts off. An ingest key plus explicit consent transfers eligible practice targets. Agents can also use the [restricted API](TOKEN-API.md). Search credentials are for trusted readers of the entire private history. Keep these separate from contributor credentials.

### Hosted review and repair

On the hosted trainer, Astra reuses previous verdicts and the lesson's approved wordings, finishes interrupted replies, then batches unresolved ones for review when the reviewer is configured and the call budget permits. If one or two losses are confirmed, it can test an additional weight in the same block or another block. It includes the exact prior accepted token path and favors preserving the newly won path. Unresolved checks still block installation. Reusing a cached protection check requires the identical verified single matrix. Fresh-wording practice and the optional story remain independent.

In an isolated Qwen replay, an existing 13-weight change had disturbed three token paths. Two replies differed only by a leading space. The third lost the required meaning. Among 198 proposed scalar values, preserving the active target path moved one candidate from rank 47 to first. One additional change at block 12, row 392, column 1163 restored the earlier answer while retaining the new target and the other seven controls. This was a rescue on a modified model. It does not measure speedup, success on new lessons or generalization.

The hosted review and database run on The Crow. This public repository provides the local classroom, opt-in sender, search client, fixtures and replay. To evaluate a future predictor, freeze the history before each new lesson and predict both path changes and confirmed misses. Compare against simple block and edit-size baselines on later runs. Keep pending decisions out of the negative class and keep overlapping prompts together. Always verify every proposed edit.

## 2026-12-28 · Interactive weight map and word history

[Open the map on The Crow](https://thecrow.ai/art-astra/#weight-map) after signing in. For an offline tour, [download the ZIP](https://github.com/WebbEnterprises/art-astra/archive/refs/heads/main.zip), extract it and open `ART-Astra-v2.html`.

- Rotate the **3D stack**, inspect one block in **Matrix**, zoom to a point and copy the exact block, row, column and flat index. Proposed and applied changes are labeled separately.
- Select a point to see its BF16 values. When a reply has been checked, the comparison describes the whole edit. The recorded follow-up shows six writes at five distinct coordinates across both rounds.
- Use **Find edits by word** to locate replies where the count of a word increased or decreased. The hosted map shows up to 32 recent writes. A separate search indexes the selected run’s recorded observations in bounded batches and shows up to 12 matches per page. Choose **Index more** when offered. A missing observation can leave a gap. The display cannot demonstrate that one particular weight caused a reply.

### Measuring lesson time

Open **Trainer diagnostics** on a hosted run to see which step is active and how time is divided between tracing, testing, checking earlier answers, review, reinforcement and saving. Question intervals begin when a main question starts and can include several follow-ups. Chapter counters start again when a new worker takes over. Search totals cover a bounded window. A candidate warning is separate from an earlier reply that still fails on the working model. The standalone replay contains no private job logs.

Both trainers defer the activation sample until at least two legal changes fall within 10% of the smallest magnitude. When a partial step wins, the solver can reuse its target measurements only with the identical patch and target batch. Every candidate considered for acceptance still undergoes the retention check.

A local two-repair CPU replay with protected answers took 13.40 and 15.64 seconds before deferral, then 9.81 and 6.29 seconds after. Both runs selected block 20 at rows 766 and 121, column 3535, and matched all 14 recorded final generations. The second repair skipped one sampling pass. Other stages also varied. These are two single runs, with no controlled estimate of the speedup across lessons.

### When a different block ranks far behind

The [rank probe](rank_probe.py) independently previews four single weights on the same stock parent. The first 23 of 255 proposals came from block 20. The first proposal from a different block ranked 24th. Each row starts from the unchanged parent. All eight earlier replies stayed identical in every row.

| Rank | Block / row / column | Target replies correct | Predicted exposure | Mean absolute lead change |
|---:|---|---:|---:|---:|
| 1 | 20 / 766 / 3535 | 2/2 | 0.003687 | 0.000968 |
| 2 | 20 / 879 / 3535 | 2/2 | 0.003799 | 0.000924 |
| 3 | 20 / 343 / 3535 | 2/2 | 0.003805 | 0.001218 |
| 24 | 14 / 469 / 46 | 0/2 | 0.570142 | 0.150859 |

Exposure equals the absolute weight change times the root mean square activation of the input column on protected examples. Rank 24 had 154.6 times the exposure and 155.9 times the observed mean absolute lead movement of rank 1. The lead for “Blue” fell from 0.22067 to 0.00352. A correct response can have little margin left.

The ratios are from a single comparison with eight controls. The experiment cannot calibrate exposure as a predictor, and no prior answer actually failed. Ranks 1 and 2 even switched order under measured movement. The normal search would stop after the first verified success. The experiment asks what would have happened at the other sites. It gives no reason to force a different block. The hosted log now records the position of the first alternative without running an extra preview.

[Recorded trials](results/rank-probe.json) · Run `python -B rank_probe.py MODEL_DIR runs/rank-probe.json` to repeat the experiment.

### Paired block comparison

We used the same stock Qwen3.5-0.8B, two public wordings and eight previously correct everyday replies. The [probe](block_risk_probe.py) ranked both signed BF16 endpoints within a 0.08 cap on sites that passed the reach screen. It tested six unique, temporary single-weight changes, restoring the starting value after each. The table shows the three joint rankings and the two rankings for the second prompt alone. The first-prompt ranking in block 23 selected the same point as its joint ranking. The [full record](results/block-risk.json) also includes the distinct first-prompt result for block 20.

| Ranking objective | Block / row / column | Weight change | Target replies correct | Weaker prior leads | Mean absolute lead change |
|---|---|---:|---:|---:|---:|
| Both questions | 23 / 903 / 66 | +0.079796 | 1/2 | 5/8 | 0.018834 |
| Both questions | 20 / 945 / 3535 | −0.079926 | 2/2 | 3/8 | 0.001399 |
| Both questions | 19 / 343 / 0 | −0.079559 | 2/2 | 4/8 | 0.036759 |
| Second question | 23 / 919 / 66 | +0.079834 | 1/2 | 4/8 | 0.020749 |
| Second question | 20 / 823 / 3535 | −0.079704 | 2/2 | 3/8 | 0.000639 |

The lead is the smallest logit advantage along an earlier answer, including its stop. A decline greater than 0.00001 counts as weaker. The last column averages the absolute size of the changes over eight answers. **Individual generation found zero changed earlier replies and zero losses in all six previews.**

Block 23 had 33 sites within reach and none predicted to meet both margins. Its joint row tests the strongest screened endpoint even though it missed that goal. For a comparison with equal success on one target, both second-question rows got that question right. The block 20 preview also corrected the first wording. This single-concept diagnostic compares selected coordinates at nearly equal movement. It establishes neither a universal block ranking nor the minimum possible edit.

Repeat with `python -B block_risk_probe.py MODEL_DIR runs/block-risk.json` after [setting up the CPU environment](README.md#run-the-local-trainer).

## 2026-12-28 · Local speed experiment

The live v2 baseline is unchanged. [Downloadable diagnostic](batch_probe.py) · [Machine-readable results](results/batch-probe.json)

We generated ten replies from each of four states of the same public Qwen3.5-0.8B parent. Eight questions check everyday knowledge. Two others track whether an earlier output changes, regardless of its correctness. The last trial includes a known interference case. Each trial restores the parent. No answer key enters generation.

All 40 generated replies in each of the two batch modes matched the individual replies in text, token IDs and stop decisions. Equal-length batching had the shortest combined time in this run, with 1.34× the throughput of solo decoding. The comparison is limited to decoding in this fixture.

| Model state | Individual, s | Equal lengths, s | Right padded, s |
|---|---:|---:|---:|
| Stock | 16.09 | 10.86 | 12.38 |
| One edit | 11.46 | 9.66 | 11.90 |
| Two edits | 14.80 | 11.20 | 13.29 |
| Interference control | 16.68 | 12.34 | 14.25 |
| Total | 59.03 | 44.06 | 51.83 |

Equal-length groups use the learner’s existing generation cache. The mixed-length alternative pads on the right, reads each row at its last real token and removes finished rows. It recomputes active prefixes every step. This compares two implementations, so the difference cannot be attributed solely to padding. The experiment used four CPU threads, rotated execution order and one timing per combination. It includes tokenization and excludes setup, grading, model edits, reviewer time and final reload.

Run `python -B batch_probe.py MODEL_DIR runs/batch-probe.json` from the project root in the [reference environment](README.md#run-the-local-trainer). The script checks the parent and exits with an error on a mismatch. Compare actual hosted question lengths, close token margins and cold reloads before changing the live settings.

## 2026-12-28 · v2 baseline

[Open ART Astra on The Crow](https://thecrow.ai/art-astra/) with your normal member access. This repository provides a standalone CPU trainer and reproducible experiments. The hosted version connects the solver to The Crow’s lesson bank, model library, grading roles, queue and saved runs. Service infrastructure and account data stay on the host.

### What to try on The Crow

Choose the same **starting checkpoint**, chapter, ideas, grader and limits as the comparison run. Use **Short** answers, **Strategic** repairs and **Adapt practice after each repair** for Astra’s adaptive path. A new profile starts with full chapters. If the comparison covered three ideas, match that scope with **Short lesson** and check the selected ideas.

| Setting | What changes |
|---|---|
| Little stories first | Optional teaching before the first question. This can change many weights. |
| Story after an exam miss | A separate scenario after the repaired question passes its wording check, when suitable material is available. A missed scenario gets its own repair. |
| Adapt practice after each repair | Test one fresh wording unaided. A miss triggers repair, then three consecutive fresh successes. Further misses reset the streak. A corrected reply earns no credit. Both story switches can be off. |

- The worker compares eligible single-weight changes across all blocks. A partial correction leads to a new measurement. A second change can land in the same block or another. Unsupported cases use the existing teaching paths.
- The live display shows the question under repair, competing blocks, location, BF16 movement and retention checks. Recorded examples are labeled separately.
- The hosted grader can accept equivalent answers. Unsettled repairs can lead to simpler questions followed by a retry of the original. A pending adaptive check holds the next exam.
- Scored exam misses become practice. Fresh scores stay separate from repeated questions. Memory replay and clean reload checks remain in the host workflow.

### Evidence and next comparisons

The [recorded CPU experiments](README.md#evidence-on-qwen35-08b) cover a single concept. They do not measure hosted chapter speed. The [review](REVIEW.md) separates exact matching from meaning.

For a fair test record elapsed time through final verification, reviewer calls, the questions and ideas actually used, prior answers retained, net changed weights and performance on unseen questions. Keep story teaching separate from repair counts. A fresh exam can differ between runs, so also compare the frozen checkpoints on the same untouched material.

**Planned experiments.** Measure time spent in ranking, replay, generation, reviewer calls and reload. Test reuse of unchanged upstream computations and batched replay against identical native generations, including stop tokens. Compare the two story options independently. No 10× speed or accuracy gain is assumed.
