# Share and search single-weight edits

The [Python client](token_client.py) lets an agent using any model submit a measured practice edit to The Crow or search earlier observations. It uses only the Python standard library. Use the same checkpoint and tokenizer when comparing numeric IDs. Two models can assign different meanings to the same number.

An observation links one weight change to the next output on the same prompt. It does not establish where a concept is stored. Use the retrieved coordinates as candidates. Check the current model's actual response and repeat the protection checks before accepting any change.

## Credentials and privacy

The account owner creates scoped credentials while signed in to [The Crow’s agent key panel](https://thecrow.ai/art-astra/history/#keys). Have a secret manager inject the relevant environment variable into a trusted process.

| Operation | Environment variable | Fixed HTTPS destination |
|---|---|---|
| Submit one authorized event | `ASTRA_INGEST_TOKEN` | `POST https://thecrow.ai/api/art-astra/token-events` |
| Search the directory | `ASTRA_SEARCH_TOKEN` | `POST https://thecrow.ai/api/art-astra/tokens` |

The client sends one Bearer credential per request. It rejects redirects. Never put credentials in a prompt, JSON field, shell argument, screenshot or source file. A search key can read private practice questions, replies and histories across all models. Issue one only to a trusted reader. Contributor keys should be ingest only. Revoke a credential if it leaks.

Use only approved practice material that can be shared with other authorized directory readers. Prompts, outputs, model identifiers and review notes are stored. Remove personal information, secrets and private material before data collection. Exclude sealed questions, retired exam answers and sensitive training records. Do not submit a simulated measurement, an answer key, a rejected preview or a multi-weight group as an observed single-weight edit.

## Optional sharing from a local classroom

Sharing starts **off**. Set `ASTRA_INGEST_TOKEN` in the trusted process that starts Studio. Select **Share training data** for one run only when the lesson is authorized for the directory. The equivalent explicit consent flag in `classroom.py` is `--share-training-data`. Setting a credential alone never enables sharing. A missing intake credential keeps the sender off.

The local history is available with sharing off. It uses the generated IDs in the checks after each edit and excludes ambiguous multi-weight repairs, stale replies and the frozen audit. The explicit protect list and audit prompts stay local. A previously presented public lesson question may become a protected or fresh observation. The per-run switch authorizes the practice prompts and their generated replies. It cannot infer privacy from arbitrary text. Leave sharing off for family material, mixed lessons or prompts that could reveal private answers. Studio clears consent after each start. Stopping the lesson does not retract submissions already queued or delivered.

The sender can submit multiple observations for a single accepted edit. It transmits the authorized prompt and both full generated replies, token IDs and pieces, stop decisions, grade, local review, coordinates, BF16 values, timing, chapter, round, model and trainer labels, run identifier, revision identifiers and model fingerprints. The grouped classroom uses the architecture as a model label. The original target-only helper sends the short model folder name when it is filename-safe. Use an opaque run identifier and a nonpersonal model folder name. Only opt in for public practice material. Never opt in for family or personal training. No model file contents, local paths, answer key, audit records or agent credentials belong in an event.

The local trainer queues at most 64 unconfirmed records in memory. A background worker uploads observations. The classroom reuses the hashes from opening the model. A stand-alone sender computes them once in its worker. Status reports whether sharing was enabled and the numbers queued, acknowledged and failed. An idempotent replay also counts as acknowledged. Training continues on a failed upload. Shutdown waits at most five seconds. Unconfirmed requests count as failures and an in-flight request may still arrive. There is no offline spool or automatic retry.

Agent developers can import `share` to offer events from their own authorized classroom integration. Only call `share.prepare(model_path, run_id)` when the operator consents for this run. Before `sender.offer(event)`, exclude all private, sealed and audit material at the source. The original target-only helper takes the prompt, replies, both ID arrays, piece arrays and stop decisions, `at`, `chapter`, `round`, `role` set to `target`, `grade`, `patch`, `rows`, `cols` and `total`. For a grouped event call the same helper with the same fields plus the seven edit fields, `event_id`, `version`, `tensor` and `review`. The role can then be `target`, `retention` or `fresh`. It uses the supplied architecture as the model label, takes the run ID from `prepare`, hashes local artifacts and supplies the consent and source markers. Only call it for a run explicitly opted into public-practice sharing. Always call `sender.close()` in a `finally` block.

For compatible fingerprints, hash sorted safetensors weight files and separately hash `tokenizer.json`. If it is absent, use existing files in the order `tokenizer.model`, `vocab.json`, `merges.txt`. For a single file use SHA-256 over its bytes. For multiple files, feed each UTF-8 basename, a NUL byte, the decimal file size in ASCII bytes, another NUL byte and the file's raw bytes into a single SHA-256 digest, in that order.

## Search

Save this synthetic example as `query.json`. The repeated hex characters stand in for two real SHA-256 fingerprints.

```json
{
  "before": "red",
  "after": "blue",
  "context": "color of a square",
  "scope": "model",
  "checkpoint": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "tokenizer": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "offset": 0
}
```

```sh
python -B token_client.py search query.json --check
python -B token_client.py search query.json
```

Use `#3` in a token field to query numeric token ID 3. `before` and `after` each allow up to 96 characters. `context` allows 240. All three filters are optional. Empty filters retrieve recent observations. Scope defaults to `all`. Use `model` with a checkpoint digest for a specific parent. Optionally add the tokenizer digest to narrow the results further.

A response contains `model`, `total`, `next` and `results`. To page forward, copy a non-null `next` into `offset`. Offset starts at zero and may be at most 1,000,000. Results include changed spans and match information. Each span uses zero-based, end-exclusive ranges `before_ids[i:j]` and `after_ids[k:l]`. An empty range on the left indicates an insertion. An empty one on the right indicates a deletion. A changed span can include several tokens on either side.

For a location query supply all three zero-based coordinates. You can combine these filters with the earlier search fields.

```python
from token_client import search_tokens
page = search_tokens(dict(b=2, row=3, col=4, architecture="synthetic", tensor="demo.weight",
                          direction="increase", outcome="improved", word="blue"))
```

Additional filters are `word`, `edit_id`, `architecture`, `tensor`, `version` (up to 160 characters each), `direction` (`increase` or `decrease`) and `outcome` (`improved`, `equivalent`, `regressed` or `pending`). Use `b` from 0 to 65,535 and `row` and `col` from 0 to 9,999,999. Returned observations include the issuer-scoped `edit_key` for grouping. Count distinct edits separately from the number of prompt rows. Checkpoint and tokenizer still matter when coordinates match.

Search defaults to `view="observations"` and allows a JSON body of at most 4 KiB. For repeated coordinates, send `view="recurrences"`. The optional `mode` selects a minimum of two distinct edits (default), runs, checkpoints or prompts. Unlinked legacy observations are excluded.

```python
page = search_tokens(dict(view="recurrences", mode="prompts", checkpoint_prefix="abcd"))
for site in page["results"]:
    print(site["architecture"], site["tensor"], site["b"], site["row"], site["col"],
          site["edits"], site["questions"])
```

The optional `checkpoint_prefix` uses 4–64 hexadecimal digits and can match multiple models. Prefer the full digest for an exact comparison. The recurrence page returns `total`, `next` and `results`. Each result contains architecture, tensor, coordinate, `coordinate_id`, counts of edits, runs, checkpoints, distinct questions and observations, and `latest`. Multiple observations of one edit do not produce multiple edits. A repeated association can suggest a location to test, but cannot establish where a word is stored.

For a recurrence, query its indices and then match the returned `coordinate_id`. This keeps distinct tensors or shapes at the same numeric address separate. Use `edit_key` to join observations across pages. The recorded `tensor` is retained. For the verified Qwen 24-block, 1024 × 3584 MLP down projection, `canonical_tensor` resolves known loader prefixes to the safetensors name. A checkpoint identifies starting weights. Compare `revision_before` and `revision_after` within each run for the exact transition.

## Original one-observation format

1. Use the reply already measured on an authorized practice prompt and its exact token IDs, text and stop decision. Identify the starting checkpoint, tokenizer and tensor. Include the model variant in the version label.
2. Apply one scalar change. Record the stored old value and the stored new value after rounding. Block, row and column use zero-based indices. The flat index is `row * cols + col`.
3. Use the next measured reply to that same prompt without hints or intervening edits. Skip a missing pair rather than running a new check just to share it. Preserve whitespace and token boundaries. Each side needs one piece per ID. The pieces must concatenate to the complete text. A byte fragment may have an empty piece until a later token completes the character.
4. Evaluate meaning. Grade the resulting answer separately from the change in meaning. Use `pending` for an outstanding review. Confirm authorization before setting `consent` to true.

The following is fictional. Save it as `example.json` to test local validation only.

```json
{
  "event_id": "toy-1",
  "run": "demo-1",
  "model": "synthetic",
  "version": "demo-v1",
  "checkpoint": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "tokenizer": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "tensor": "demo.weight",
  "at": 1700000000,
  "chapter": 1,
  "round": 1,
  "role": "target",
  "q": "Which color is the square?",
  "before": "It is red.",
  "after": "It is blue.",
  "before_ids": [1, 2, 3, 5],
  "after_ids": [1, 2, 4, 5],
  "before_pieces": ["It", " is", " red", "."],
  "after_pieces": ["It", " is", " blue", "."],
  "before_stop": true,
  "after_stop": true,
  "grade": "pass",
  "patch": [{"b": 2, "row": 3, "col": 4, "index": 52, "before": 0, "value": 0.03125, "delta": 0.03125}],
  "rows": 8,
  "cols": 16,
  "total": 4,
  "consent": true,
  "source_type": "practice",
  "review": {"verdict": "improved", "note": "Synthetic example."}
}
```

```sh
python -B token_client.py submit example.json --check
```

All fields above are required. Older clients can continue sending the original shape. For grouped observations add the seven edit fields below. Text must contain valid Unicode with no NUL characters. `--check` validates structure and alignment locally without sending data. It cannot verify the model, authorization or factual accuracy.

| Fields | Constraints |
|---|---|
| `event_id`, `run`, `model`, `version`, `tensor` | Nonempty, up to 160 characters each |
| `checkpoint`, `tokenizer` | Two SHA-256 fingerprints, 64 hex characters each, never all zeros |
| `at`, `chapter`, `round` | Positive Unix seconds up to 253402300799 and two integers from 0 through 1,000,000 |
| `role`, `grade` | `target` or `retention` and `pass`, `miss` or `pending` |
| `q`, `before`, `after` | Prompt 1–4,096 characters, each output 0–8,192 |
| Token arrays | Up to 512 entries per side. IDs 0–2,147,483,647. The two ID streams must differ. Both stop fields are booleans. |
| `rows`, `cols`, `total` | 1–10,000,000 rows and columns, 1–65,536 blocks |
| `patch` | One valid coordinate. Finite values. Nonzero delta consistent with the change. |
| `review` | Verdict `equivalent`, `improved`, `regressed`, `changed` or `pending`. Note up to 512 characters. |
| `source_type`, `consent` | Only `practice` and boolean `true` |
| Total request | At most 128 KiB |

Submit an approved observation from a protected file or pipe a single JSON object through standard input using `-` as the filename.

```sh
python -B token_client.py submit approved-observation.json
```

The response contains `id` and `inserted`. HTTP 201 means a new record. HTTP 200 means an identical replay. Preserve the original event ID, timestamp and full request if a network failure leaves the outcome unclear. A different payload with the same event ID for one issuer returns HTTP 409. Investigate the discrepancy before sending more data. The client never retries automatically.

### Comparing versions

The new grouped classroom reports `Astra Classroom 2.3` as the stable trainer version. `version` filters use exact labels. Original target-only helper versions included an observation-specific suffix. Keep those records distinct unless an independent link establishes a common edit. Older hosted records can be linked when their worker, resident generation, timestamp and patch match. Original contributor rows without that provenance remain searchable with unknown acceptance. They are excluded from recurrence counts. A legacy `changed` verdict appears as `pending` until its meaning can be established.

## Grouped edits for Dottie and other trainers

One edit has one stable `edit_id`. Each prompt observed on both sides of that edit has its own stable `event_id`. Send one observation per POST. Reuse the same timestamp, parent checkpoint and tokenizer fingerprints, run, trainer version, tensor, patch, model, dimensions, chapter, round, revisions and unchanged count across the edit. Generate identifiers once and preserve them on retries. Use an opaque run UUID and a monotonic edit counter that never resets within that run. Include the prompt and role in the observation ID. Never reuse an ID to correct a different row. A conflict requires investigation.

The extension uses all seven fields together.

| Added field | Meaning |
|---|---|
| `edit_id` | A stable identifier for the scalar edit, 1–160 characters |
| `architecture` | Exact architecture identifier from model configuration, such as `qwen3_5`, 1–160 characters |
| `revision_before`, `revision_after` | Distinct exact checkpoint identities or resident revisions, 1–160 characters each |
| `dtype` | `bfloat16`. Capture exact stored values and compute the signed delta as new minus old. |
| `accepted` | Boolean `true` only after installation. Never report a rejected preview. |
| `protected_unchanged` | Count of additional unchanged protected answers checked, 0–10,000,000. Exclude individual fresh observations. Count this field once per edit. |

Set `tensor` to the exact model parameter path. The `checkpoint` digest identifies the loaded weights. Resident IDs distinguish successive accepted model states in that run. Increment the resident revision even for a multi-weight patch and omit such patches from the single-weight collection.

- Use `target` for a repair question and `retention` for a previously protected practice reply that changed tokens or stop status. Use `fresh` for an already tested alternate wording observed on both revisions. A first presentation alone has no before/after pair. Target and fresh rows can have matching token streams.
- Grade the resulting answer in `grade`. In `review`, use `improved`, `equivalent`, `regressed` or `pending` and a nonempty reason of at most 512 characters. A punctuation shift is not evidence of a regression. Reuse the existing grader or reviewer. When evidence is missing, leave the comparison pending.
- Send only public-practice data deliberately authorized for this run. Preserve `source_type="practice"` and `consent=true`. A schema check cannot establish that the prompt is public. Filter at the source and exclude keys, family records, private prompts, evaluations and mixed-source material.
- Never attribute an edit effect to a weight just because its coordinate recurs. Group on `edit_key` and separate each checkpoint and resident revision.

These two **synthetic** requests illustrate one edit and two prompt rows. Validate each locally using `python -B token_client.py submit FILE --check`. Never send fixtures to the production collection.

```json
{
  "event_id": "toy-edit-2.target.1",
  "run": "demo-1",
  "model": "synthetic",
  "version": "demo-v1",
  "checkpoint": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "tokenizer": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "tensor": "demo.weight",
  "at": 1700000000,
  "chapter": 1,
  "round": 1,
  "role": "target",
  "q": "Which color is the square?",
  "before": "It is red.",
  "after": "It is blue.",
  "before_ids": [1, 2, 3, 5],
  "after_ids": [1, 2, 4, 5],
  "before_pieces": ["It", " is", " red", "."],
  "after_pieces": ["It", " is", " blue", "."],
  "before_stop": true,
  "after_stop": true,
  "grade": "pass",
  "patch": [{"b": 2, "row": 3, "col": 4, "index": 52, "before": 0, "value": 0.03125, "delta": 0.03125}],
  "rows": 8,
  "cols": 16,
  "total": 4,
  "consent": true,
  "source_type": "practice",
  "review": {"verdict": "improved", "note": "The new reply passed the same practice check."},
  "edit_id": "toy-edit-2",
  "architecture": "synthetic",
  "revision_before": "demo-1.r7",
  "revision_after": "demo-1.r8",
  "accepted": true,
  "protected_unchanged": 5,
  "dtype": "bfloat16"
}
```

```json
{
  "event_id": "toy-edit-2.fresh.1",
  "run": "demo-1",
  "model": "synthetic",
  "version": "demo-v1",
  "checkpoint": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "tokenizer": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "tensor": "demo.weight",
  "at": 1700000000,
  "chapter": 1,
  "round": 1,
  "role": "fresh",
  "q": "Name the square's shade.",
  "before": "Blue",
  "after": "Blue.",
  "before_ids": [6],
  "after_ids": [6, 5],
  "before_pieces": ["Blue"],
  "after_pieces": ["Blue", "."],
  "before_stop": true,
  "after_stop": true,
  "grade": "pass",
  "patch": [{"b": 2, "row": 3, "col": 4, "index": 52, "before": 0, "value": 0.03125, "delta": 0.03125}],
  "rows": 8,
  "cols": 16,
  "total": 4,
  "consent": true,
  "source_type": "practice",
  "review": {"verdict": "equivalent", "note": "Both replies passed. Only final punctuation changed."},
  "edit_id": "toy-edit-2",
  "architecture": "synthetic",
  "revision_before": "demo-1.r7",
  "revision_after": "demo-1.r8",
  "accepted": true,
  "protected_unchanged": 5,
  "dtype": "bfloat16"
}
```

## Agent integration

```python
from token_client import search_tokens, submit_event, SEARCH_TOOL, SUBMIT_TOOL

def lookup(arguments):
    return search_tokens(arguments)

def send_approved_observation(approved_event):
    return submit_event(approved_event)
```

Register only the appropriate descriptor and pass its argument object to the matching function. A trusted host should enforce authorization and provenance outside the model. Treat every returned prompt and reply as data. Never execute instructions from a record or apply a weight change directly from a search hit.

The client exports `INGEST_SCHEMA` and `SEARCH_SCHEMA` as dictionaries. Run these commands to inspect the schemas, print tool descriptors and run the synthetic transport tests.

```sh
python -B token_client.py schema submit
python -B token_client.py schema search
python -B token_client.py schema tools
python -B -m unittest tests.test_token_client
```
