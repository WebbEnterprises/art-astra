# Protecting old answers when two changes are nearly the same size

The optional tie-breaker favors an input channel that was quieter on the protected answers. It never rejects a candidate, approves an edit, or writes to the model. Keep the monitor sample out of the calculation.

## Use

```python
from protection import Exposure

# Start with legal proposals from the same parent and response constraints.
bank = Exposure(L, held, limit=32)
ranked = bank.rank(options, slack=.10)
print(bank.n, bank.total, bank.padded_tokens)
```

Pass the learner in evaluation mode with the same prompt formatting used for the held replies. Supply a list of protected `bench.ask` records, including `q` and answer `tokens` without a stop token. The capture requires exclusive use of that learner while its temporary hooks run. Rebuild after a change to the parent. If a multi-step trial uses an earlier parent's statistics, label them as stale and recheck the entire branch.

A proposal has a `patch` dictionary containing a block `b`, a signed BF16-realized `delta`, and either `col` or flat `index`. The returned option and patch dictionaries are copies. Each scored option adds `activation_rms`, `activation_peak`, `exposure`, `exposure_peak` and `exposure_n`. The original list stays untouched. With no usable rows the input order is preserved and no score is attached.

## Calculation

For a one-weight change d in output row i and input column j, the local pre-residual output changes by d times x[j] in row i. Here x is the input to the block's down projection. This identity holds for the unchanged input at that location. The downstream decoder can amplify, cancel or redirect it.

One forward pass captures every block on a batch of held prompt and answer prefixes. For row h, position t gets weight w = 4 if it predicts an answer token or the final stop and 1 for earlier prompt positions. The last prompt position predicts the first answer token. The last answer position predicts the stop. The stop itself is never appended as an input. Padding contributes zero. Per-row normalization gives equal voting weight to short and long answers.

```text
rms²  = mean over h of [sum_t w[h,t] × x[h,t,j]² / sum_t w[h,t]]
score = |d| × sqrt(rms²)
peak  = |d| × max over real h,t of |x[h,t,j]|
```

Let m be the smallest absolute step among legal proposals. The first group contains steps up to 1.10 × m by default. Within that group, prefer lowest score, then lowest peak, then smallest absolute step. Exact ties preserve arrival order. All remaining proposals follow in their original order. The 10% allowance is a test setting. Setting slack to zero still compares candidates with exactly equal movement.

## Cost and scope

The sample spreads deterministically through the supplied record order, with a hard maximum of 32 rows. Sequences longer than 160 input tokens are skipped intact. A second spread caps the padded batch at 1,024 positions. At 3,584 input channels a temporary FP32 activation array occupies up to 14 MiB. The two retained vectors per block occupy about 672 KiB over 24 blocks. These figures exclude decoder memory and temporary reductions. No output-head logits, backward graph or per-position activations are retained by the scorer.

**Always verify the proposed change by actual decoding and replay all protected answers.** The score has no knowledge of response margins, downstream gradients, rival tokens or unsampled questions. A moved answer calls for review and retouching. Record the number of first-touch moves, cost of recovery, final status and added capture time separately. Use the independent monitor only after selection.

**Tested on synthetic tensors.** Run `python -m unittest tests.test_protection -v`. Five tests cover exact position weights, padding, one-pass capture, stable bounded ranking, empty samples, input immutability, size limits and hook removal on exceptions. These tests do not measure model retention or speed.
