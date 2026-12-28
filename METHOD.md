# Selecting a weight and knowing when to stop

## A question about a location

For each prompt, teacher forcing is used only to locate a possible correction. Free generation with no answer supplied determines whether it worked. The local solver considers the capitalized short name both with and without an initial space, after removing duplicate tokenizations. The desired next token competes with other high-scoring tokens at every answer position and at the stop. A leading space can change the entire sequence. An accepted synonym needs a valid teaching target or an independent grading decision.

For a desired token and rival, let the logit gap be m. Let x be the input to the down projection in a block, z its output and W the matrix. For output row r and input column c, the local slope is

    a[b,r,c] = sum over positions t of (∂m/∂z[b,t,r]) x[b,t,c]

One backward sweep can serve independent question rows by differentiating the sum of their margins. A screen uses the Cauchy–Schwarz bound on this dot product. When even that bound times the legal change cannot cover the shortfall of a route’s weakest gap, the corresponding row or column cannot finish that route on this linear estimate. It may still help another route or a multi-step solution.

A candidate scalar step d should satisfy each selected inequality m + a d ≥ 0.045 and |d| ≤ 0.08. For positive slopes the inequality supplies a lower endpoint and for negative slopes an upper endpoint. Intersect those intervals across wordings and answer positions, round the new weight inward to BF16 and test legal endpoints. The solver tracks weak token positions and selected rivals. It does not enumerate every possible phrase or competitor combination. The screen cannot prove a global minimum in a nonlinear network.

## Protecting what already works

The first ordering is by absolute step size. Among candidates near the smallest legal step, estimate the immediate change on earlier answers as |d| times the weighted root mean square of the input column. The peak is a second tie-breaker. Answer positions receive extra weight. This estimates local disturbance. Its relation to the probability of forgetting is uncalibrated. The exposure order did not change the winning first proposal in either initial repair. A causal benefit remains unmeasured.

Check the full target path on the perturbed model and replay previously correct prompts. On a failed check, record what moved, try a different location, and include up to two short affected rows in the next fit. Partial repairs can reuse the same derivative trace only on the identical branch. After any actual new touch the next step starts with a fresh measurement. Same-block and cross-block candidates both compete. When a branch works the solver tests smaller subsets of its recorded values, including non-nested subsets. A verified singleton ends the search. The search does not claim to have exhausted smaller combinations over every weight in the model.

The local replay cache stores states entering every fourth block subject to a budget. A change at block 20 cannot change inputs produced only by blocks 0–19. Fingerprints of the skipped down matrices, parent-scoped cache lifetime and a low-margin solo fallback help detect stale state. All previous questions are rechecked after a committed group. Only one owner mutates the in-memory weights. Batch independent prompts and let PyTorch parallelize the heavy matrix operations. Never run two mutating candidates against the same live model.

## What was measured

| Experiment | Baseline | Alternative | Limits |
|---|---|---|---|
| 14 mixed-length prompts, 4 CPU threads | Serial 18.65 and 20.49 s | Single batch 12.08 and 10.53 s | Mean-time ratio 1.73×. Identical tokens and stops on this fixture. |
| Same 14 prompts, 8 CPU threads | No matched 8-thread serial baseline | Batch 7.79 s | One run. Thread count differs from the four-thread baseline. |
| Three historical previews, 10 rows each | Solo 38.99 s | 18.88 s plus 4.34 s setup | 1.68× including setup. Same loss sets for 30 checks. Two rows deliberately retained earlier outputs. |
| Continuation | Four retired misses following 14 held answers | 22/22 after four extra writes at three new locations | 172.43 s including local load and evaluation. One question was already corrected by an earlier repair. |

These are local timings for individual stages. A faster replay can still leave overall teaching time unchanged when many candidates require new decoding. Measure end-to-end seconds per retained new answer, including review and the cold check, against the same frozen parent and question bank.

## The one-weight control

[The recovery experiment](results/recovery.json) asks whether the recorded block 19 value could be found directly. From stock, `reproduce.py` computes joint proposals for two questions and writes them to disk before opening the [reference value](results/verify19.json). On 24 down projections containing 88,080,384 scalars, the screen yielded 127 sites and 255 value proposals. One proposal matched block 19, row 115, column 0 exactly. The control then tested it in RAM and confirmed that both questions passed and previously correct answers held. Finding the known value in this set does not establish that a blind ranking would pick it first.

The main trainer uses a separate selection policy. It takes up to three leading proposals per step by default, probes them against the actual model and remeasures after a partial step. Its default five-site budget applies to each search. Six writes across a sequence of repairs can leave only five changed weights because an earlier site may be revisited. The result log records both measures.

## Reproduction map

- [Solver](astra.py), [route derivatives](arms/dot_resolver.py), [BF16 grid](floors/sparse.py), [protection](protection.py), [replay cache](retention.py)
- [Local training](classroom.py), [retired-question continuation](graduate.py), [cold ablation](cold.py), [same-exam comparison](cold_round.py)
- [Batch timings](results/exam.json), [cache timings](results/replay.json), [failure case](results/graduate-pilot.json), [manual scoring](REVIEW.md)
