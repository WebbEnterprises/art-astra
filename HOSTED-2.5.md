# ART Astra 2.5 · What to measure

[Open 2.5](https://thecrow.ai/art-astra-2-5/) · [Open 2.4](https://thecrow.ai/art-astra/) · [2.4 reference results](HOSTED-2.4.md)

The two trainers share a model catalog and a queue. Each has its own jobs, controls, preferences, checkpoints and exports. A completed 2.4 model can start a new 2.5 lesson. A paused 2.4 lesson stays with 2.4. Both use the existing history store. The trainer version distinguishes new 2.5 observations. A two-cell result stays a joint repair.

The current or latest lesson and scorecard appear first. The interactive block chart and weight map follow the scorecard, ahead of the search diagnostics. No example run is loaded into the 2.5 dashboard. With an empty history you see lesson setup.

## Starting from supplied questions

For a new one-at-a-time lesson choose **Short** answers and turn **Little stories first** off. Leave **Pre-run test questions** and the general survey off for immediate practice. With **Asked** protection the three baseline questions still run first. Wide protection requests extra everyday guards.

Astra reads each idea’s `teach`, `lessons` and `practice` in order. It excludes duplicates within that idea, empty wording, prompts containing the answer and matches to supplied sealed questions. Each idea needs usable practice. A missing set is reported with its idea name. No teacher call pads the opening queue. The blind question checker can flag unclear prompts in the background, so the live total can shrink. When an answer needs a meaning review, Astra can include up to three upcoming questions about that idea. They still get their own turns.

A miss can trigger a simpler question, a repair, or a fresh wording. Keep **Adapt practice after each repair** on for the one-then-three rule. The first fresh success ends that check. A fresh miss requires three consecutive fresh successes. **Story after an exam miss** is independent. The exam writer can supply missing sealed items at exam time. Long and mixed answers, lessons taught together, explicit pre-stories and prepared queues retain the existing workflow.

Green means right and dark green means repaired. The outline tracks the current question during protection checks. Select a completed mark to inspect its answer. During pre-stories the displayed story number belongs to the current idea. The separate step count includes repeated training passes and plain questions.

An isolated startup test used only the practice fields and answer metadata from 57 bundled chapters. All 57 reached the first supplied question with model responses stubbed and no live teacher calls. This tests the order of operations. Measure time to the first real answer, retention and sealed scores separately. Compare the actual number of supplied and generated questions in each run before attributing timing changes to the solver.

## Focused retries

Choose **Short**, one question at a time and **Strategic**. The new search runs automatically. It keeps the existing shared repair and ordinary attempts. If these leave the answer wrong, Astra asks the same question again. A pass needs no further edit. If the grade is pending, it waits for review. A confirmed repeat miss triggers the following steps.

1. Trace the target tokens, stop and alternative spellings against their rivals. For each candidate weight, estimate how a signed movement changes each token margin. Intersect the allowed intervals along a path and allow any approved path to win. Snap candidate values to BF16 inside the interval. The per-cell movement cap is 0.08.
2. Scan each unused block. On very broad screens, shortlist up to 4,096 locations per block per goal by absolute sensitivity to the limiting rivals. Keep up to 12 options per block. Prefer small movements, use prior-answer exposure to break close ties and test different blocks when available. Up to four full single-weight candidates and two partial moves start a sweep.
3. Try a full correction or a fraction of the remaining margin gap. Start by dividing the shortfall to a 0.045 margin over the remaining steps. On later sweeps try other fractions. Measure the actual result after each provisional change. Recompute the competing tokens and gradients on the changed model. Carry up to two promising paths to the next depth. Each path has at most one weight per block and three blocks in total. These limits apply to the focused search. Earlier repair strategies retain their own limits.
4. Recheck previously held answers starting at the earliest changed block. A changed wording can still pass on meaning. Up to two confirmed losses can guide another touch. Pending reviews block acceptance. Check smaller subsets at their recorded values, reusing known failures. Near the time limit Astra can keep a verified combination and record that reduction was deferred. The host then asks the question without help.
5. If needed, teach simpler questions and return to the original. A changed model or remaining alternatives can trigger one more focused sweep in this turn. If no verified repair emerges, save the question and pause before the exam. **Resume** rechecks that question first and favors untried values from the last 128 recorded single-weight probes. Unsupported prompts return to the ordinary review process. A finite search can miss a solution.

The repair panel shows the search number, tested blocks, longest path, trials and the selected blocks in order. The score strip records a reinforcement recheck on its own row. On older jobs, a duplicate red lesson entry for a reinforcement-only question needs a later recorded pass and a matching held reply before cleanup. Uncertain records stay visible.

### Isolated practice results

The [measurements](results/focus-25.json) use the [pinned Qwen3.5-0.8B model](model-lock.json) on four CPU threads. The test took the seven initially wrong answers from the ten public fit questions in [phrasing.json](examples/phrasing.json). The stock model was restored for each question. The focused solver ran directly, with optional prefix reuse enabled and local scoring. Each completed attempt was decoded again with the eight [control questions](examples/lesson.json). The two unresolved prompts were rerun from stock with a second sweep. The live teaching loop can also change the model between searches through simpler practice.

| Public practice prompt | First sweep | Second sweep if needed | Held after test |
|---|---|---|---|
| Three duodenum misses tested independently | One cell in block 20 for each | — | 8/8 each |
| Thinner lower leg bone | 18 → 12 | — | 8/8 |
| Calf bone | Unresolved | 21 → 18 → 20 | 8/8 |
| Slender outside bone | 11 → 18 → 21 | — | 8/8 |
| Lateral malleolus | Unresolved | Unresolved | 8/8 |

For the two first-sweep combinations, a clean model with each proper nonempty subset still said “Tibia.” At the recorded values, the full pair and full triple each produced “Fibula.” Other coordinates or step sizes could work too. A sequence of weights is joint evidence. The results measure direct repair of practice prompts. They do not estimate transfer to unseen questions, chapter accuracy or a speedup.

Run the following from the repository root to check the recorded coordinate bounds, BF16 values, subset coverage and counts. It reads the evidence without loading the model or executing the private trainer.

```sh
python -m unittest discover -s tests -p 'test_focused_25.py'
```

### Separate meaning check

One candidate for “The lateral malleolus is part of which bone?” changed the answer to “What do you call a baby cat?” from “kitten” to “Feline kitten.” The offline run had no reviewer to approve this alternative. On a separate stock reset, I added one exact question-and-reply approval to the local verdict cache. Astra selected blocks 12 → 21 and answered “Fibula.” The other seven control answers passed the original local check and the kitten answer matched the approved meaning. This test leaves the six-of-seven comparison above unchanged. The live trainer has no special case for this wording. Its reviewer has to judge changes in context.

The same coordinate in block 21, row 952, column 3241 appeared in the slender-bone repair and this separate ankle check. Both started at −0.00665283203125. The respective final values were 0.056396484375 and 0.064453125. Both changes belonged to combinations. This is a repeat observation on one checkpoint, with no evidence that this coordinate alone represents the concept.

## Two independent controls

Choose **Short** answers and **Strategic** repairs. Keep **Adapt practice after each repair** enabled. Story settings are separate.

- **Try the same column** starts on. Keep the usual search across blocks. Only after one provisional change, one or two confirmed losses and the explicit 40,000-proposal limit does the trainer reuse the current trace. It tries other rows in that column with the original scalar still active. A pending meaning review cannot trigger it. An unsuccessful attempt returns to ordinary review. This switch has no effect on a shared search that finds no first weight.
- **Reuse unchanged blocks** starts off. Turn it on for the CPU timing comparison. In one search, an unchanged input to a block can be reused if it comes from at or before the earliest changed block in both previews. The cache is limited to one bank with up to 16 MiB of retained tensor storage. A different prompt group, an unsupported configuration or an earlier edit can require a rebuild or a full pass. The bank is discarded before installation. Protection checks, unaided replies and file verification stay separate.

The most recent search strip reports the number of weights installed in memory, whether the column search ran, how many target checks reused a prefix and how long the search took. A candidate in RAM must still pass the rest of teaching and verification.

## Why try the same column?

For a down projection, one column reads the same input feature across output rows. The output rows send it in different directions. Two rows can be far apart numerically and still be useful together. For a token margin m, the search estimates the slope at row r and column c by summing input activation times margin sensitivity over the relevant positions.

$$
s_{r,c}=\sum_t x_{t,c}\frac{\partial m}{\partial y_{t,r}},
\qquad m_{\mathrm{pred}}=m+s_{r,c}\,\Delta w.
$$

A spelling must meet every active token constraint. A question can use any accepted spelling. All questions must have a working spelling at the same stored BF16 value. The interval calculation solves the linear approximation. Actual model checks decide which proposals work. The solver rechecks smaller subsets of a winning patch at their recorded values. A successful pair only establishes that those values worked together.

## Local CPU evidence

Public practice with [the pinned model](model-lock.json), Qwen3.5-0.8B, 24 blocks, BF16 storage, four CPU threads, PyTorch 2.16.0+cpu and Transformers 5.27.1. All timings below exclude loading. These checks used local scoring and temporary storage.

### A difficult repair

A deliberately large recorded first edit helped both Tungsten and Tellurium while displacing Scandium. The usual joint search exceeded its proposal limit. The fallback used the same trace to evaluate 1,023 other rows and found 809 candidate values. It took 9.96 ms and 10.54 ms on two executions. The two complete solver calls took 30.21 s and 26.96 s, including replay of the recorded proposal, candidate verification and subset checks. Finding that first proposal and the separate decode audit are outside those times.

| Block | Row | Column | Original weight | Trial weight |
|---:|---:|---:|---:|---:|
| 12 | 510 | 1163 | −0.002960205078125 | 0.07666015625 |
| 12 | 130 | 1163 | −0.0015106201171875 | −0.019775390625 |

The two runs repeated the same case. Each one-cell subset failed at least one condition. The pair passed both targets, all 16 protected answers and four additional wordings that were correct beforehand. The harness restored all 24 blocks after each run. In three other selected cases where the ordinary search completed, prioritizing the column solved the same two of three cases in seven probes versus five for ordinary ordering. This is why the fallback is conditional.

### Replay timing

All 139 per-prompt margins in 65 paired previews were exactly equal to full replay on this setup. The table covers three prompts and six warm checks per block after setup. The final column compares total time across seven calls including setup.

| Block | Full median | Reuse median | Warm speedup | Including setup |
|---:|---:|---:|---:|---:|
| 3 | 0.760 s | 0.640 s | 1.19× | 1.21× |
| 14 | 0.812 s | 0.336 s | 2.42× | 2.05× |
| 20 | 0.896 s | 0.186 s | 4.83× | 3.24× |
| 23 | 0.976 s | 0.091 s | 10.68× | 4.55× |

These are target checks. Speed gives no evidence that a late block is safer to edit. A successful first probe has nothing to reuse.

### What did the shared repair teach?

Both switches were on during these isolated checks of the 2.5 shared path. Each case started from stock weights. Correct controls included already-correct practice wordings, so the columns overlap. Additional public probes ran before reinforcement.

| Case | Practice before → after | Protected | Extra probes | Net edits | Shared search |
|---|---:|---:|---:|---:|---:|
| Duodenum | 2/5 → 5/5 | 10/10 | 3/6 | 1 | 4.73 s |
| Fibula | 1/5 → 1/5 | 11/11 | 1/6 | 0 | 2.80 s |

The first case used block 20, row 610, column 3535. The first probe worked, so replay had no hit. The second case had no shared candidate and handed off to individual teaching. The isolated test stopped there. Neither case measures an entire lesson. The additional probes show why the teaching loop still matters.

## Verification and next tests

- A confirmed miss after an interrupted review now starts the three-fresh-success rule. A successful retry of the original wording cannot earn new wording credit. A scripted test reproduced a premature pass on 2.4.
- A perfect in-memory exam still needs its clean reload. Reusing that proof at the end of the chapter requires matching protected coverage, judgments, live matrix bytes and saved block contents in the same worker. Swapping two scalar values preserves the old sums but invalidates this check. Ambiguity calls for another reload. The starting model folder is assumed read-only during a run.
- The private trainer passed 119 existing tests and 65 release tests locally. These include synthetic proof checks. The complete 57-chapter comparison remains open.

Run the public numerical check from this branch with NumPy and SciPy installed.

```sh
python -m unittest discover -s tests -p 'test_column_25.py'
```

The [fixture](tests/column_25.json) contains a selected 13-row slice of the public element trace. The test reproduces the six BF16 endpoints in this slice, including the winning signed movement of −0.0182647705078125. The full-scan counts and digest are recorded metadata. This small test does not reproduce full model inference, the live reviewer, or the timing study.

For the next paired test, start all arms from the same read-only model with identical lessons, agents, story settings and CPU allocation. Test 2.4, 2.5 with both switches off, each switch alone, then both. Alternate order across runs. Record whole-lesson time, searches reaching the limit, protection warnings after meaning review, actual protected losses after reload, net changed cells, independent fresh probes and first sealed score. Report offsets from the first row separately from predicted slope and include other-block controls. Repaired exam misses become practice. Keep a separate unseen set for the comparison.
