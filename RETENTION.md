# Replay protected answers in RAM

Build one replay object on the unedited parent. Supply protected answers already scored by `bench.ask`. Use a single private CPU worker in evaluation mode and serialized down-projection previews.

```python
from arms import split
from retention import Replay

guard = Replay(L, held, stride=4, margin=.02, max_mb=128)
try:
    for patch in proposals:
        with split.preview(L, patch):
            first = min((p["b"] for p in patch), default=None)
            report = guard.check(first)
            print(report)
finally:
    guard.invalidate()
```

The Dot bank keeps inputs to every fourth block. The check restarts from the closest checkpoint at or before the earliest touched block. It compares skipped down-projection contents against the parent to catch earlier edits, including writes through `.data`. Replaying a candidate never updates parent checkpoints. Unknown starts, an invalidated cache, or an over-budget cache trigger full individual decoding.

`fast` counts previously accepted paths whose answer tokens and terminal stop still beat competitors by the required margin. Uncertain, changed or untrusted rows go to `bench.ask(..., alone=True)`. A changed reply can still pass. `out` indexes failed rows in the original roster. `seconds` includes prefix checks and fallback grading. Measure construction separately. `cache_bytes` measures retained bank tensor storage. The MiB budget excludes the model, temporary allocations and Python objects.

This is advisory evidence. Full-precision teacher forcing and single-example greedy generation may round differently. Independently decode every retained answer before acceptance, including stricter lesson-specific requirements. Do not mix workers, alter model settings or mutate other parameters during replay. Invalidate and rebuild after a commit, roster change, adapter merge, template change, or new parent. Explicit invalidation permanently disables reuse on that instance. Run the model-free checks with `python -m unittest tests.test_retention`.
