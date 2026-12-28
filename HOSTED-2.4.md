# One weight for three misses

[ART Astra 2.4](https://thecrow.ai/art-astra/) uses a shared search in **Short** and **Strategic** lessons. Watch **Latest shared repair** during a lesson. A single repair can help several phrasings at once. The same edit can still leave gaps on new questions.

## Local check of the hosted code

One CPU run per method on the public duodenum example. Both started from the same stock weights with the same ten protected answers. The three misses were the same in both arms. Each method was checked against the five original questions and six additional public questions before reinforcement.

| Measurement | Individual repairs | Shared repair |
|---|---:|---:|
| Practice before | 2/5 | 2/5 |
| Practice after | 5/5 | 5/5 |
| Original protections after | 10/10 | 10/10 |
| Additional public questions | 5/6 | 3/6 |
| Scalar values changed at the end | 4 | 1 |
| Candidate tests | 8 | 1 |
| Search and installation | 21.19 s | 5.78 s |
| Repair calls including local history I/O | 23.066 s | 8.022 s |

Search and installation were 3.67 times as fast for this one case, with 75% fewer net weight changes. The timing excludes setup, finding eligible questions, follow-up generation, reinforcement, external review and chapter exams. The wider repair-call timing includes local recording overhead. Neither measures full lesson throughput. The six additional prompts were public development examples, so their scores cannot establish generalization on a sealed exam.

In the shared arm the screen examined 24 blocks, found 257 reachable coordinates and retained eight sites with 16 possible values. One forward and one backward pass traced six candidate answer paths. The first tested value passed. Block 20, row 610, column 3535 changed from 0.0023040771484375 to 0.07080078125. The ten protected replies retained their tokens and stops. The local history recorded one accepted scalar edit and three distinct improved observations.

On **fibula**, four wordings missed and 11 correct answers were protected. No common site cleared the relaxed screen. The shared attempt made zero changes and recorded no accepted event. The usual individual repair was next. The isolated test ended at that handoff. Skipping a redundant full trace took the failed search from 9.53 to 4.46 seconds in separate runs. All 11 guards held, practice remained 1/5 and additional questions scored 1/6.

## What the trainer checks

1. Collect up to four eligible queued practice questions for the same concept and answer. Keep already-correct openings and relevant correct contrast questions protected. Exclude exam, fresh, ambiguous and pending targets.
2. Trace the weakest active margin for each alternative spelling. Form an allowed range of BF16 values per route. Merge alternatives for each question and intersect across questions. Rank proposed changes by size, using activation exposure to break close calls. Exposure is a forecast.
3. Check the complete target paths and stops on the temporarily edited model. Replay protections and use the existing meaning reviewer for changed answers. A narrow miss can justify a larger step, a confirmed loss can justify a smaller step. Allow up to two extra values per search. Reject pending protection decisions.
4. If needed, trace the fuller set of active margins at a lower threshold. Skip that trace when the weaker set already has no joint BF16 solution at the lower threshold with numerical slack. This exclusion applies only to that linear approximation. Return unsolved cases to the ordinary lesson.
5. Install a successful scalar in RAM, generate each answer unaided, and record actual grades. A new trial size is separate from visiting a weight again in a later accepted edit. Only measured, eligible output pairs belong in coordinate history. Repeated coordinates alone do not establish a fixed meaning.
6. With adaptive practice enabled, verify each repaired wording on fresh material. A first fresh pass can end reinforcement. A fresh miss requires repair and three consecutive fresh successes, subject to the normal lesson limits. Stories are optional. Exams remain separate.

## How to compare

The source questions are in [phrasing.json](examples/phrasing.json) and the eight unrelated guards are in [lesson.json](examples/lesson.json). Use [the pinned model](model-lock.json), the [CPU dependencies](requirements.txt), PyTorch 2.16.0+cpu and four CPU threads. Each arm begins at an untouched Qwen3.5-0.8B checkpoint. No external grader was called. The local answer key judged all outputs.

For duodenum, guard the eight controls, the correctly answered contrast and the correct opening among the first four. In the individual arm, re-ask each subsequent miss after the previous edit, skipping it if it already passes. Protect each repaired answer. In the shared arm, try the three misses together. Compare every down-projection matrix against its starting copy. Recheck the five prompts and original guards with clean decoding, then test the six additional wordings. For fibula, protect the initial correct answer and two correct contrasts in addition to the eight controls.

These numbers were collected with the hosted search, retention and recording code running locally in an isolated lesson harness. The harness used a local key and stopped before follow-up teaching. The [public CLI experiment](PHRASING.md) is independently runnable and uses a different setup. The online service includes its own queue, reviewer and lesson workflow. To measure production impact, compare full lessons from the same starting checkpoint, including time spent on ordinary fallback and reinforcement, fresh accuracy, protection losses and final net weights.
