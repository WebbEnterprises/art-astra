"""Opt-in uploader tests using artificial events, temporary files and mocked HTTP."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import share


def example():
    return dict(q="Toy shape?",before="A dot",after="A line",before_ids=[1,2],after_ids=[1,3],
                before_pieces=["A"," dot"],after_pieces=["A"," line"],before_stop=True,
                after_stop=True,at=1700000000,chapter=1,round=0,role="target",grade="pass",
                patch=[dict(b=1,row=0,col=2,index=2,before=0.,value=.03125,delta=.03125)],
                rows=4,cols=4,total=2)


class Share(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/"toy-model"
        self.root.mkdir()
        (self.root/"model.safetensors").write_bytes(b"toy")
        (self.root/"tokenizer.json").write_bytes(b"vocab")
        env=patch.dict(os.environ,{"ASTRA_INGEST_TOKEN":"synthetic-intake-only"})
        env.start()
        self.addCleanup(env.stop)
        transport=patch.object(share.token_client,"submit_event",return_value={"id":1,"inserted":True})
        self.send=transport.start()
        self.addCleanup(transport.stop)

    def begin(self):
        sender=share.prepare(self.root,"opaque-run")
        self.addCleanup(sender.close)
        return sender

    def test_no_key_no_io(self):
        del os.environ["ASTRA_INGEST_TOKEN"]
        with patch.object(share,"_inputs") as files:
            sender=self.begin()
            self.assertFalse(sender.offer(example()))
            self.assertEqual(sender.status(),dict(enabled=False,queued=0,sent=0,failed=0))
            files.assert_not_called()
        self.send.assert_not_called()

    def test_no_data_until_offered_and_idempotent(self):
        sender=self.begin()
        self.send.assert_not_called()
        e=example()
        self.assertTrue(sender.offer(e))
        e["patch"][0]["index"]=3
        self.assertTrue(sender.offer(example()))
        sender.close()
        self.assertEqual(sender.status(),dict(enabled=True,queued=0,sent=2,failed=0))
        a,b=(c.args[0] for c in self.send.call_args_list)
        self.assertEqual(a,b)
        self.assertEqual(a["patch"][0]["index"],2)
        self.assertEqual(a["checkpoint"],sha256(b"toy").hexdigest())
        self.assertEqual(a["tokenizer"],sha256(b"vocab").hexdigest())
        self.assertEqual(a["model"],"toy-model")
        self.assertNotIn(str(self.root),str(a))
        self.assertTrue(a["consent"])
        self.assertEqual(a["source_type"],"practice")
        self.assertEqual(a["review"]["verdict"],"pending")

    def test_shards_sorted_and_fallback_tokenizer(self):
        (self.root/"tokenizer.json").unlink()
        (self.root/"vocab.json").write_bytes(b"v")
        (self.root/"merges.txt").write_bytes(b"ab")
        (self.root/"a.safetensors").write_bytes(b"XX")
        sender=self.begin()
        sender.offer(example())
        sender.close()
        a=self.send.call_args.args[0]
        self.assertEqual(a["checkpoint"],sha256(b"a.safetensors\x002\x00XXmodel.safetensors\x003\x00toy").hexdigest())
        self.assertEqual(a["tokenizer"],sha256(b"vocab.json\x001\x00vmerges.txt\x002\x00ab").hexdigest())

    def test_invalid_sealed_duplicate_weights_and_stale_model(self):
        sender=self.begin()
        for edit in [dict(sealed=True),dict(role="audit"),dict(role="retention"),
                     dict(source_type="exam"),dict(patch=example()["patch"]*2),
                     dict(grade="unknown"),dict(at=260000000000),dict(q="a\x00c")]:
            self.assertFalse(sender.offer(dict(example(),**edit)))
        (self.root/"model.safetensors").write_bytes(b"new")
        self.assertTrue(sender.offer(example()))
        sender.close()
        self.assertEqual(sender.status()["failed"],9)
        self.send.assert_not_called()

    def test_error_without_retry_or_disclosure(self):
        sender=self.begin()
        self.send.side_effect=RuntimeError("sensitive")
        sender.offer(example())
        sender.close()
        sender.close()
        self.send.assert_called_once()
        self.assertEqual(sender.status(),dict(enabled=True,queued=0,sent=0,failed=1))

    def test_limited_queue_and_shutdown(self):
        started=threading.Event()
        release=threading.Event()
        def stall(payload):
            started.set()
            release.wait(2)
        self.send.side_effect=stall
        sender=self.begin()
        try:
            with patch.object(share,"_QUEUE_LIMIT",2), patch.object(share,"_CLOSE_SECONDS",.01):
                sender.offer(example())
                self.assertTrue(started.wait(1))
                self.assertTrue(sender.offer(example()))
                self.assertFalse(sender.offer(example()))
                self.assertEqual(sender.status()["queued"],2)
                t=time.monotonic()
                sender.close()
                self.assertLess(time.monotonic()-t,1)
                self.assertEqual(sender.status(),dict(enabled=True,queued=0,sent=0,failed=3))
        finally:
            release.set()
            sender._worker.join(1)
        self.send.assert_called_once()

    def test_grouped_public_practice_without_model_reload(self):
        """The identity and model hashes pass through one pinned manifest read."""
        import train
        (self.root/'config.json').write_text('{"model_type":"toy"}')
        provenance={}
        self.assertEqual(train.fingerprint(self.root,history=provenance),
                         train.fingerprint(self.root))
        self.assertEqual(provenance['checkpoint'],sha256(b'toy').hexdigest())
        self.assertEqual(provenance['tokenizer'],sha256(b'vocab').hexdigest())
        sender=share.prepare(self.root,'opaque-run',identity=provenance)
        self.addCleanup(sender.close)
        event=dict(example(),version='toy 2',tensor='toy.layers.1.mlp.down_proj.weight',
                   architecture='toy',edit_id='edit.1',revision_before='r0',revision_after='r1',
                   accepted=True,protected_unchanged=12,dtype='bfloat16',
                   review={'verdict':'improved','note':'The practice answer passed after repair.'})
        with patch.object(share,'_digest',side_effect=AssertionError('Unexpected rehash')):
            for q,role in [('Question 1','target'),('Question 2','retention'),('Question 3','fresh')]:
                event.update(q=q,role=role,event_id=share.observation_id(event['edit_id'],role,q))
                self.assertTrue(sender.offer(event))
            sender.close()
        self.assertEqual(sender.status()['sent'],3)
        calls=[c.args[0] for c in self.send.call_args_list]
        self.assertEqual({a['edit_id'] for a in calls},{'edit.1'})
        self.assertEqual(len({a['event_id'] for a in calls}),3)
        self.assertTrue(all(a['model']=='toy' and a['tokenizer']==provenance['tokenizer'] for a in calls))
        for body in calls:
            share.token_client.validate_event(body)
            self.assertNotIn('toy-model',str(body))

    def test_identity_with_shards_and_fallback_tokenizer(self):
        import train
        (self.root/'config.json').write_text('{}')
        (self.root/'tokenizer.json').unlink()
        (self.root/'tokenizer.model').write_bytes(b'M')
        (self.root/'vocab.json').write_bytes(b'v')
        (self.root/'merges.txt').write_bytes(b'a')
        (self.root/'a.safetensors').write_bytes(b'x')
        identity={}
        self.assertEqual(train.fingerprint(self.root,history=identity),train.fingerprint(self.root))
        self.assertEqual(identity['checkpoint'],sha256(b'a.safetensors\x001\x00xmodel.safetensors\x003\x00toy').hexdigest())
        self.assertEqual(identity['tokenizer'],sha256(b'tokenizer.model\x001\x00Mvocab.json\x001\x00vmerges.txt\x001\x00a').hexdigest())
        (self.root/'a.safetensors').write_bytes(b'changed')
        sender=share.prepare(self.root,'run',identity=identity)
        self.assertFalse(sender.offer(example()))
        self.assertFalse(sender.status()['enabled'])
        self.send.assert_not_called()
