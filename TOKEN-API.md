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

The local history is available with sharing off. It uses the generated IDs in the checks after each edit and excludes ambiguous multi-weight repairs, stale replies and the frozen audit. Retention observations for earlier practice questions stay local. Studio clears consent after each start. Stopping the lesson does not retract submissions already queued or delivered.

The sender accepts one observed weight change for a practice target. It sends the prompt and both full replies, token IDs and pieces, the grade, scalar coordinates and values, timing, chapter, round, model label, run identifier and model fingerprints. The review remains pending. The sender uses a short, filename-safe model folder name when available. Use a pseudonymous folder name and an opaque run identifier. No model file contents, local paths, answer key, audit records or agent credentials belong in an event.

The local trainer queues at most 64 unconfirmed records in memory. A background worker computes hashes once and uploads observations. Status reports whether sharing was enabled and the numbers queued, acknowledged and failed. An idempotent replay also counts as acknowledged. Training continues on a failed upload. Shutdown waits at most five seconds. Unconfirmed requests count as failures and an in-flight request may still arrive. There is no offline spool or automatic retry.

Agent developers can import `share` to offer events from their own authorized classroom integration. Only call `share.prepare(model_path, run_id)` when the operator consents for this run. Before `sender.offer(event)`, exclude all private, sealed and audit material at the source. The sender requires exactly the prompt, replies, both ID arrays, piece arrays and stop decisions, `at`, `chapter`, `round`, `role` set to `target`, `grade`, `patch`, `rows`, `cols` and `total` from the example below. It supplies the rest. Always call `sender.close()` in a `finally` block.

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

## Capture one observation

1. Generate the actual reply on a practice prompt and save its exact token IDs, text and stop decision. Identify the starting checkpoint, tokenizer and tensor. Include the model variant in the version label.
2. Apply one scalar change. Record the stored values before and after rounding. Block, row and column use zero-based indices. The flat index is `row * cols + col`.
3. Generate the same prompt without hints or other intervening edits. Preserve whitespace and token boundaries. Each side needs one piece per ID. The pieces must concatenate to the complete text. A byte fragment may have an empty piece until a later token completes the character.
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

All event fields are required. Only the listed fields are accepted. Text must contain valid Unicode with no NUL characters. `--check` validates structure and alignment locally without sending data. It cannot verify the model, authorization or factual accuracy.

| Fields | Constraints |
|---|---|
| `event_id`, `run`, `model`, `version`, `tensor` | Nonempty, up to 160 characters each |
| `checkpoint`, `tokenizer` | Two SHA-256 fingerprints, 64 hex characters each |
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
