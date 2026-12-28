# Can five wordings share a weight?

This is an opt-in CPU experiment on the public Qwen3.5-0.8B checkpoint. The hosted Astra trainer is unchanged. No online lesson, sealed exam, contributor key or hosted edit history was used.

## Results

**Both grouped repairs chose block 20, row 610, column 3535 on the duodenum task.** Three opening replies changed from wrong to right. Two had already passed. All eight ordinary protections retained exactly the same tokens. The five-question group took longer than checking the fifth after fitting four.

### Duodenum

| Opening strategy | Repair seconds | Net cells | Opening correct | Ordinary protections | Six fresh questions, strict | Six fresh questions, reviewed | Two contrasts, reviewed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | — | 0 | 2/5 | 8/8 | 1/6 | 2/6 | 1/2 |
| One at a time | 83.23 | 4 | 5/5 | 8/8 | 4/6 | 5/6 | 1/2 |
| Four, then recheck the fifth | 21.78 | 1 | 5/5 | 8/8 | 1/6 | 3/6 | 2/2 |
| Five together | 33.11 | 1 | 5/5 | 8/8 | 1/6 | 3/6 | 2/2 |

The four-question group completed the opening repair 3.82× as fast as sequential repair in this run. The five-question group achieved 2.51×. For both, the one scalar went from 0.0023040771484375 to 0.06689453125 in `model.language_model.layers.20.mlp.down_proj.weight`. Both had nine predicted sites before the first preview. The fifth opening wording was already correct on stock. This is not evidence that four is always optimal.

**Which meanings counted?** The reviewed scores are an explicit reading of the recorded, stopped outputs after the test. They did not influence selection. No remote judge was used.

| Fresh question topic | Stock | Sequential | Both grouped strategies |
| --- | --- | --- | --- |
| Segment before the jejunum | Too broad | Correct | Incorrect |
| Where the stomach empties | Incorrect | Correct | Correct sentence |
| C-shaped intestinal segment | Incorrect | Correct | Incorrect |
| Common bile duct opening | Correct sentence | Correct sentence | Correct sentence |
| Segment following the pylorus | Incorrect | Incorrect | Incorrect |
| Receives bile and stomach contents | Correct | Correct | Correct |

Count the complete sentences “Common bile duct opens into the duodenum.” and “Stomach empties into the duodenum.” as correct for their respective questions. The latter appeared only in the grouped results. On the contrast asking about the last section, both groups answered “Small intestine ends at the ileum.” The strict key rejected this correct sentence. Stock and sequential answered “Jejunum.” All four answered the liver question correctly.

### Fibula

| Opening strategy | Repair seconds | Net cells | Opening correct | Ordinary protections, strict | Six fresh questions, strict | Six fresh questions, reviewed | Two contrasts, reviewed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | — | 0 | 1/5 | 8/8 | 1/6 | 1/6 | 2/2 |
| One at a time, incomplete | 32.19 | 1 | 2/5 | 7/8 | 0/6 | 1/6 | 1/2 |
| Four, stopped for review | 26.22 | 0 | 1/5 | 8/8 | 1/6 | 1/6 | 2/2 |
| Five, stopped for review | 30.61 | 0 | 1/5 | 8/8 | 1/6 | 1/6 | 2/2 |

Neither grouped search found a verified repair in the two-touch budget. The sequential arm made one partial edit at block 12, row 548, column 1163. It spent the next search trying to return “Feline kitten” to “kitten,” leaving the other openings unresolved. Both refer to a baby cat, so all eight protections still passed by meaning. For the question asking what bone pairs with the tibia, “Tibia and fibula” also counts by meaning. The shinbone answer changed from “Tibia” to “Femur,” a substantive regression on a neighboring concept.

The [recorded comparison](results/phrasing-probe.json) contains the questions, complete outputs, token IDs, stop status, proposals tested and net coordinates. The score tables above preserve the local classroom's strict results alongside a separate interpretation. These are small, unblinded observations. No multi-cell result is attributed to any one coordinate.

For the anatomical terms in the fixtures, see [Cleveland Clinic on the fibula](https://my.clevelandclinic.org/health/body/23122-fibula-calf-bone) and [the NCBI Bookshelf anatomy entry for the duodenum](https://www.ncbi.nlm.nih.gov/books/NBK482390/).

### Why timing the trace matters

Astra already tried alternative token paths and could fit up to four opening questions together. The earlier trace packs **four token paths** into a forward pass. Five questions in these fixtures yield ten paths because the tokenizer treats the leading space differently. We compared the same five questions with the same set of candidate constraints, varying only the maximum rows per forward pass.

| Five-question set | Earlier forward / backward | Wider forward / backward | Earlier trace, two runs total | Wider trace, two runs total |
| --- | ---: | ---: | ---: | ---: |
| Fibula | 3 / 7 | 1 / 3 | 29.50 s | 29.04 s |
| Duodenum | 3 / 6 | 1 / 2 | 24.02 s | 23.70 s |
| Total | | | 53.52 s | 52.73 s |

The wall time fell by 1.46% across these four pairs. Individual timings varied considerably more. We cannot establish a reliable speedup from this comparison. A larger batch can reuse work but also does more padded operations and requires more memory. The CPU environment used four PyTorch threads and the reference implementations for linear attention and causal convolution.

[Trace records](results/trace-probe.json) include both timing orders. The first instrument checked path and rival identities and active row offsets. The sampled gradient deltas assume aligned active rows. The current rerun script also checks the token position and rival rank of each active derivative. Wider execution changed some floating-point margins by up to 0.000044. Replay is still required.

## How the proposal works

For each wording, consider every token of each accepted spelling, including its stop. For a target token with logit margin $m$ over a rival, let $g_{t,r}$ be the derivative of that margin with respect to down-projection output row $r$ at position $t$. Let $x_{t,c}$ be the input at column $c$. A single change $d$ to weight $(r,c)$ produces the first-order approximation

$$m(d) \approx m(0) + d \sum_t g_{t,r}x_{t,c}.$$

The sum is over positions through the predicting position. Different batch rows are independent. Differentiating the sum of one margin per route against separate perturbations keeps their gradients separate. A gradient taken only against the shared parameter would mix them. Several weak margins on the same route require more reverse sweeps.

1. For one token path, intersect the inequalities $m_i + a_i d \ge 0.045$ with the per-touch limit $|d|\le 0.08$. Snap the resulting absolute weight inward to the BF16 grid.
2. **Union** the permitted ranges of alternative paths within one question. A spelling with a leading space can succeed even if the other spelling fails.
3. **Intersect** those unions across different questions. A common value must pass every question. The [interval sweep](route_intervals.py) sorts opening and closing positions on the BF16 grid. With five binary spelling choices it avoids 32 separate combinations. Duplicate alternatives within a prompt count once.
4. The [shared proposal pass](shared_routes.py) first asks which prompt has the worst margin even on its best path. Any shared linear solution must be able to fix at least one path on this prompt. Screen that necessary condition in all 24 down projections, then check the survivors against all active constraints. The multi-step branch still receives the full trace.
5. Evaluate proposed endpoints with the actual network, all vocabulary rivals and stopping decisions. Retain the usual protected-answer checks. If another touch is needed, refresh the gradients on the updated branch. Test smaller subsets at the recorded values before accepting a multi-weight patch.

The interval arithmetic applies to the selected local inequalities. This implementation uses the two leading rivals, activating constraints below 0.8 and 0.4 respectively, and sends only selected endpoints for verification. Merging overlapping ranges can omit an interior candidate that would work on the nonlinear model. A new competitor can appear after the edit. Neither a successful two-cell repair nor a failed single-cell search proves global minimality.

### A second experiment when full agreement fails

The [one-sweep records](results/coverage-probe.json) show what was predicted and what actually happened.

| Topic | Predicted new passes on first proposal | Measured new passes | Protection result | Time including verification |
| --- | ---: | ---: | --- | ---: |
| Fibula | 3 | 1 | Shinbone changed to femur. No candidate accepted. | 37.30 s |
| Duodenum | 3 | 3 | Eight ordinary answers and the already correct contrast held. | 21.22 s |

The duodenum proposal used one forward pass and one backward sweep for discovery. Verification required additional forwards. It independently selected block 20, row 610, column 3535 again, this time ending at 0.07080078125. It passed 5/5 openings and 3/6 fresh questions by meaning. Both contrast questions passed by meaning. Only the liver question was initially correct and locked. The method used a different margin target of 0.16 and a separate screen, so this is not a timing isolation of backward-pass count.

On fibula, the first trial also changed “kitten” to “Feline kitten.” The local exact key flagged this as well as the real loss on the tibia question. Two other locations failed to gain an opening answer. All three were restored.

[Coverage probe](coverage_probe.py) uses one backward sweep per search by following only the weakest active margin of each route. The weak point may be a later token or a stop. It ranks individual movements by estimated number of additional correct prompts, smallest magnitude and remaining shortfall. It tests up to three proposals from different blocks, admitting the first measured improvement that keeps earlier passes and protections. It recomputes after a successful touch. It tests singletons if two touches finish the group.

This is a more permissive mathematical screen with a strict measurement gate. It runs separately from the classroom. Initially correct contrast questions are protected in this follow-up. Contrasts served as diagnostics in the first comparison. Because that change followed inspection of an error, use the follow-up for debugging and reserve new questions for a future comparison.

## Do the same coordinates matter on both topics?

Two block 12 candidates recurred across topics in column 1163. They came from different resident states. The positive row 510 movement was part of a **pair** during sequential duodenum repair. A test removing either member failed on that state. Row 548 was a rejected positive proposal there. The fibula search tried negative movements at both locations.

To isolate each effect, [the control script](coordinate_probe.py) starts from the exact same stock checkpoint for each trial. It moves one scalar, decodes the same six prompts, restores all down projections and verifies their digests. It repeats the baseline after the last trial. The [full record](results/coordinate-probe.json) includes the exact values, token IDs and stopping decisions. The table trims spaces.

| Stock-model prompt | Stock | Row 510, −0.072235 | Row 548, −0.043884 | Both positive trials, separately |
| --- | --- | --- | --- | --- |
| Thinner lower leg bone | Tibia | Fibula | Fibula | Tibia |
| Shinbone | Tibia | Femur | Femur | Tibia |
| First section beyond the stomach | Jejunum | Jejunum | Jejunum | Jejunum |
| Common bile duct destination | Jejunum | Small intestine | Jejunum | Jejunum |
| Baby cat | kitten | Feline kitten | Feline kitten | kitten |
| Bone with the lateral malleolus | Tibia | Tibia | Tibia | Tibia |

Both negative trials improved the intended short answer, broke an adjacent fact and preserved the meaning of the baby-cat answer. Row 510 additionally changed the digestive-system reply without making it specific enough. The positive trials used +0.079620 and +0.012634 respectively. They changed spacing in one response. These unequal sizes prevent a direction-only conclusion. Neither positive move produced the intended digestive answer on stock.

This small post-hoc panel shows why a coordinate lookup should include the prior model state, direction, magnitude and question. It does not establish a permanent mapping, the cause of the pattern, or a general rule for the whole column. All control trials stayed outside the shared research database.

## Reproduce on CPU

Use the [project setup](README.md) and [pinned checkpoint](model-lock.json). Run from the repository root. Each output must be a new file outside the model folder.

```sh
python -B reproduce.py --check
python -B -m unittest discover -s tests
python -B trace_probe.py MODEL_DIR rerun/trace.json
python -B phrasing_probe.py MODEL_DIR rerun/phrasing.json
python -B coverage_probe.py MODEL_DIR rerun/coverage.json
python -B coordinate_probe.py MODEL_DIR rerun/coordinate.json
```

The [fixture](examples/phrasing.json) contains two groups of five same-answer questions, six diagnostic phrasings and two neighboring concepts per group. The eight ordinary protections come from [the public lesson](examples/lesson.json). These are deliberately small public tests. They do not establish performance on novel concepts. Exact normalized short answers and a stop are required for the primary scores. Review the recorded outputs to assess meaning.

The first comparison uses one opening question at a time, four then one, or five together. Each arm sees all five initial replies and protects previously correct answers. It refreshes outstanding prompts after every applied repair. The two-site limit and three trials per step apply per search. Total work can differ across arms. The clock includes repair, retention setup, guard checks and remeasurement. It excludes model loading, first presentation, stock restoration and final scoring. Orders reverse between the two topics. Each repair strategy ran once per topic.

The initial comparison checks every writable matrix against its starting digest after each arm and each preview. The reference run replayed each final net patch directly. The rerun script replays the same accepted movements in order to cover repeated edits to one cell. All models remain in RAM. No trainer files are overwritten.

## Try this in the local teaching loop

Use the ordinary classroom lesson schema. Add a fifth entry to a concept's `questions` only if the same short answer is correct for each one. Keep the `practice`, `contrast` and `audit` lists distinct. The comparison fixture has its own diagnostic schema.

```sh
python -B classroom.py MODEL_DIR MY_LESSON.json runs/shared.json --shared-five
```

The switch enables the wider full-margin proposal and the fifth opening question. The default remains four. It leaves the existing repair queue, protection checks and unseen practice policy intact. A correct first fresh reply can advance. A missed first fresh reply triggers repair and requires three consecutive fresh successes. An opening prompt or recheck never earns that credit. The audit remains separate. Data sharing stays off. The one-sweep coverage experiment is a separate script.
