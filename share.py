"""Optional one-way uploads for explicitly opted-in classroom runs.

Instantiate with prepare only after consent. Neither importing this module
nor starting a lesson without consent opens a connection. The background
worker retains pending records only in memory. It never sees model weights
in its outgoing data, signs in to a browser, or pulls records into training.
"""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import threading

import token_client


_QUEUE_LIMIT = 64
_CLOSE_SECONDS = 5.0
_FIELDS = frozenset("""q before after before_ids after_ids before_pieces after_pieces
                       before_stop after_stop at chapter round role grade patch rows cols total""".split())


_V2_FIELDS = _FIELDS | token_client.EDIT_FIELDS.keys() | {"event_id","version","tensor","review"}


class UnsupportedParent(ValueError):
    """The model layout cannot supply both history fingerprints."""


def _inputs(folder):
    weights = sorted(folder.glob("*.safetensors"))
    tokenizer = [folder/"tokenizer.json"]
    if not tokenizer[0].is_file():
        tokenizer = [folder/f for f in ("tokenizer.model","vocab.json","merges.txt")
                     if (folder/f).is_file()]
    if not weights or not tokenizer or not all(p.is_file() for p in weights):
        raise UnsupportedParent("Missing checkpoint or tokenizer")
    return weights, tokenizer


def _state(files):
    return [(p.name, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)
            for p in files for s in (p.stat(),)]


def _digest(files, cancel=None, individual=None):
    # A single file uses its ordinary SHA-256. Each shard of a multipart
    # artifact starts with its UTF-8 filename, NUL, ASCII byte count, NUL.
    h = hashlib.sha256()
    for path in files:
        if len(files)>1:
            h.update(path.name.encode("utf8")+b"\0"+str(path.stat().st_size).encode("ascii")+b"\0")
        # The classroom also needs a per-file manifest. Compute both in one pass.
        own = hashlib.sha256() if individual is not None and len(files)>1 else None
        with path.open("rb") as f:
            while cancel is None or not cancel.is_set():
                chunk = f.read(4*1024*1024)
                if not chunk:
                    break
                h.update(chunk)
                if own is not None:
                    own.update(chunk)
            else:
                raise RuntimeError("Upload interrupted")
        if individual is not None:
            individual[path.name] = (own or h).hexdigest()
    return h.hexdigest()


def identify(folder, individual):
    """Capture both directory digests as the classroom hashes its local parent."""
    files = _inputs(folder)
    state = _state(files[0]+files[1])
    checkpoint,tokenizer = (_digest(group,individual=individual) for group in files)
    if files!=_inputs(folder) or state!=_state(files[0]+files[1]):
        raise ValueError("Model files changed during fingerprinting")
    return dict(checkpoint=checkpoint,tokenizer=tokenizer,state=state)


def observation_id(edit_id,role,q):
    """One stable ID per measured prompt and role under a specific edit."""
    return hashlib.sha256(json.dumps([edit_id,role,q],separators=(",",":")).encode()).hexdigest()


def _credential():
    value = os.environ.get("ASTRA_INGEST_TOKEN","").strip()
    if not re.fullmatch(r"[!-~]+",value):
        return None
    return hashlib.sha256(value.encode("ascii")).digest()


class Sender:
    """One bounded sender per consented run. No disk spool or automatic retry."""

    def __init__(self, model_path, run_id, identity=None):
        self._condition = threading.Condition()
        self._cancel = threading.Event()
        self._pending = deque()
        self._closing = False
        self._active = self._sent = self._failed = 0
        self._worker = None
        self._credential = _credential()
        if not self._credential:
            return
        try:
            folder = Path(model_path)
            # Never transmit a path. Treat a run identifier as an opaque label.
            if not isinstance(run_id,str) or not re.fullmatch(r"[\w.-]{1,128}",run_id,re.ASCII):
                raise ValueError("Use a pseudonymous run identifier")
            self._run = run_id
            self._folder = folder
            self._model = (folder.name if re.fullmatch(r"[\w.-]{1,120}",folder.name,re.ASCII)
                           and folder.name not in (".","..") else "local-model")
            self._files = _inputs(folder)
            self._initial = _state(self._files[0]+self._files[1])
            self._hashes = None
            if identity is not None:
                if self._initial!=identity["state"]:
                    raise ValueError("Fingerprinted parent changed before loading")
                self._hashes = (identity["checkpoint"],identity["tokenizer"])
            self._worker = threading.Thread(target=self._process,daemon=True,name="astra-share")
            self._worker.start()
        except Exception:
            self._worker = None
            self._failed = 1

    def status(self):
        with self._condition:
            return dict(enabled=self._worker is not None, queued=len(self._pending)+self._active,
                        sent=self._sent, failed=self._failed)

    def offer(self, event):
        """Accept one measured single change, without waiting on disk or HTTP."""
        if self._worker is None:
            return False
        try:
            if type(event) is not dict:
                raise ValueError("Expected a practice observation")
            # Two exact allowlists prevent extra training fields from leaking.
            if set(event)==_V2_FIELDS:
                # Never infer user or model names from a local directory.
                body = dict(event,model=event["architecture"])
            elif set(event)==_FIELDS and event["role"]=="target":
                identity = json.dumps([self._run,event["at"],event["chapter"],event["round"],
                                       event["q"],event["patch"]],sort_keys=True,allow_nan=False)
                uid = hashlib.sha256(identity.encode()).hexdigest()
                body = dict(event,event_id=uid,model=self._model,version="astra-local-v2-"+uid[:12],
                            tensor=f"layers.{event['patch'][0]['b']}.mlp.down_proj.weight",
                            review=dict(verdict="pending",note=""))
            else:
                raise ValueError("Expected an authorized practice observation")
            body.update(run=self._run,source_type="practice",consent=True)
            if self._hashes:
                body["checkpoint"],body["tokenizer"] = self._hashes
            frozen = json.loads(token_client._event_body(body,pending_hashes=not self._hashes))
            with self._condition:
                if self._closing or len(self._pending)+self._active>=_QUEUE_LIMIT:
                    self._failed += 1
                    return False
                self._pending.append(frozen)
                self._condition.notify()
                return True
        except Exception:
            with self._condition:
                self._failed += 1
            return False

    def _process(self):
        hashes = self._hashes
        while True:
            with self._condition:
                self._condition.wait_for(lambda:self._pending or self._closing)
                if not self._pending or self._cancel.is_set():
                    return
                self._active = 1
                payload = self._pending.popleft()
            ok = False
            try:
                if self._files != _inputs(self._folder):
                    raise ValueError("Model file set changed")
                if hashes is None:
                    hashes = tuple(_digest(group,self._cancel) for group in self._files)
                if self._initial != _state(self._files[0]+self._files[1]):
                    raise ValueError("Model files changed")
                if self._credential!=_credential() or self._cancel.is_set():
                    raise ValueError("Sharing interrupted")
                payload["checkpoint"],payload["tokenizer"] = hashes
                token_client.submit_event(payload)
                ok = True
            except Exception:
                # The caller receives numeric status only. No content or
                # credentials go into exception logs or model artifacts.
                pass
            finally:
                del payload
            with self._condition:
                if self._cancel.is_set():
                    return
                self._active = 0
                if ok:
                    self._sent += 1
                else:
                    self._failed += 1

    def close(self):
        """Wait at most five seconds. An already issued POST may finish later."""
        if self._worker is None:
            return
        with self._condition:
            if self._closing:
                return
            self._closing = True
            self._condition.notify()
        self._worker.join(timeout=_CLOSE_SECONDS)
        with self._condition:
            if self._worker.is_alive():
                self._cancel.set()
                self._failed += len(self._pending)+self._active
                self._active = 0
                self._pending.clear()


def prepare(model_path, run_id, *, identity=None):
    """Call only after explicit consent for this run. Credentials alone never opt in."""
    return Sender(model_path,run_id,identity)
