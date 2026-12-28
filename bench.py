"""Local public-fixture loader and retention checks for the Astra experiments."""
from pathlib import Path
from itertools import chain
import json
import os
import sys
import tempfile

VENDOR = Path(__file__).resolve().parent / "art-duet"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
CH = str(VENDOR / "art_server" / "duet_trainer_v11" / "chapters") + os.sep


def load(model):
    from art_server.engine.learner import Learner
    return Learner(str(model), maxnew=64, nthreads=4)


def ideas():
    path = Path(CH) / "01-anatomy-quinn.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [dict(topic, ch="01") for topic in data["concepts"]]


def flat(values):
    return list(chain.from_iterable(flat(v) if isinstance(v, list) else [v] for v in values))


def item(concept, question):
    return {"q": question, "forms": concept["forms"], "rivals": concept.get("rivals", []),
            "term": concept["term"], "cid": f"{concept['ch']}/{concept['id']}"}


def ask(L, items, alone=False):
    from art_server.engine.learner import grade
    questions = [it["q"] for it in items]
    if not questions:
        return []
    replies = L.reply_many(questions, bmax=1 if alone else 16, maxnew=64)
    scored = []
    for it, reply in zip(items, replies, strict=True):
        verdict = grade(reply, it["forms"], it.get("rivals", []))
        tokens = [int(t) for t in reply["tokens"] if t not in L.stops]
        scored.append(dict(it, right=verdict["hit"], tokens=tokens, text=reply["text"]))
    return scored


def still(L, rows):
    missed = [i for i, r in enumerate(ask(L, rows)) if not r["right"]]
    solo = ask(L, [rows[i] for i in missed], alone=True)
    return [i for i, r in zip(missed, solo, strict=True) if not r["right"]]


def save(out, record):
    """Write a complete JSON record even when another process is reading it."""
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, indent=1, allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
