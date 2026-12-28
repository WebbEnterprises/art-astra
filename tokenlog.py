"""Align two actual generated token streams without retokenizing either string.

Both sides of a span are zero-based half-open ranges. An empty range on the
left means insertion, an empty range on the right means deletion. A changed run
can cover several tokens on either side. The stop decision is separate because
the generator doesn't include an end marker in its output IDs.
"""
from difflib import SequenceMatcher


def spans(before_ids, after_ids):
    """An ordered diff over IDs. Repeated tokens can have ambiguous alignments."""
    return [dict(i=i, j=j, k=k, l=l)
            for op, i, j, k, l in SequenceMatcher(
                None, before_ids, after_ids, autojunk=False).get_opcodes()
            if op != 'equal']


def pieces(tokenizer, ids, text):
    """Return a piece per ID with ''.join(pieces) equal to the generated text.

    Decoding a single ID in isolation can produce a replacement character or
    miss whitespace. Use only the part of each decoded prefix that stays
    stable through all longer prefixes. An incomplete UTF-8 fragment can map
    to an empty piece until a later token completes the character.
    """
    ids = list(ids)
    if tokenizer.decode(ids) != text:
        raise ValueError('Output does not match generated IDs')
    if not ids:
        if text:
            raise ValueError('Nonempty output has no generated IDs')
        return []
    # The common case, including byte-level tokenizers on ordinary text.
    parts = [tokenizer.decode([t]) for t in ids]
    if ''.join(parts) == text:
        return parts
    ends = [0]*(len(ids)+1)
    ends[-1] = len(text)
    for n in range(len(ids)-1, 0, -1):
        prefix = tokenizer.decode(ids[:n])
        limit = min(len(prefix), ends[n+1])
        i = 0
        while i < limit and prefix[i] == text[i]:
            i += 1
        ends[n] = i
    return [text[a:b] for a,b in zip(ends, ends[1:])]
