"""Synthetic records and fake network transports only."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch

import token_client as client


def fixture():
    return dict(event_id="toy-1",run="demo-1",model="synthetic",version="demo-v1",
                checkpoint="a"*64,tokenizer="b"*64,tensor="demo.weight",at=1700000000,
                chapter=1,round=1,role="target",q="Which color is the square?",
                before="It is red.",after="It is blue.",before_ids=[1,2,3,5],after_ids=[1,2,4,5],
                before_pieces=["It"," is"," red","."],after_pieces=["It"," is"," blue","."],
                before_stop=True,after_stop=True,grade="pass",rows=8,cols=16,total=4,
                patch=[dict(b=2,row=3,col=4,index=52,before=0.,value=.03125,delta=.03125)],
                consent=True,source_type="practice",review=dict(verdict="improved",note="Synthetic example."))


class TokenClient(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ,{client.INGEST_ENV:"test-intake-only",client.SEARCH_ENV:"test-search-only"})
        p.start()
        self.addCleanup(p.stop)
        transport = patch.object(client.http.client,"HTTPSConnection")
        self.host = transport.start()
        self.addCleanup(transport.stop)
        self.conn = self.host.return_value
        self.reply = self.conn.getresponse.return_value

    def respond(self,status,body):
        self.reply.status = status
        self.reply.read.return_value = json.dumps(body).encode()

    def test_submit_exact_replay_conflict(self):
        obj = fixture()
        self.respond(201,dict(id=9,inserted=True))
        self.assertTrue(client.submit_event(obj)["inserted"])
        self.assertEqual(self.host.call_args.args,("thecrow.ai",))
        ctx = self.host.call_args.kwargs["context"]
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_mode,ssl.CERT_REQUIRED)
        args = self.conn.request.call_args
        self.assertEqual(args.args,("POST","/api/art-astra/token-events"))
        self.assertEqual(args.kwargs["headers"]["Authorization"],"Bearer test-intake-only")
        self.assertEqual(json.loads(args.kwargs["body"]),obj)
        self.assertNotIn(b"test-",args.kwargs["body"])
        self.respond(200,dict(id=9,inserted=False))
        self.assertFalse(client.submit_event(obj)["inserted"])
        self.respond(409,{"message":"private details"})
        with self.assertRaises(client.ClientError) as exc:
            client.submit_event(dict(obj,version="new"))
        self.assertEqual(exc.exception.status,409)
        self.assertNotIn("private",str(exc.exception))
        self.assertEqual(self.conn.close.call_count,3)

    def test_scope_and_token_selection(self):
        del os.environ[client.INGEST_ENV]
        self.respond(200,dict(total=0,next=None,model="mock",results=[]))
        self.assertEqual(client.search_tokens({})["total"],0)
        query = dict(before="#3",after="blue",context="color",scope="model",
                     checkpoint="a"*64,tokenizer="b"*64,offset=12)
        client.search_tokens(query)
        args = self.conn.request.call_args
        self.assertEqual(args.args,("POST","/api/art-astra/tokens"))
        self.assertEqual(args.kwargs["headers"]["Authorization"],"Bearer test-search-only")
        self.assertEqual(json.loads(args.kwargs["body"]),query)
        with self.assertRaises(client.ClientError):
            client.submit_event(fixture())
        self.assertEqual(self.conn.request.call_count,2)

    def test_refuse_redirect_and_sensitive_errors(self):
        self.respond(307,{"location":"https://invalid.example","message":"private"})
        with self.assertRaisesRegex(client.ClientError,"redirect"):
            client.submit_event(fixture())
        self.conn.request.assert_called_once()
        self.reply.read.assert_not_called()
        self.conn.request.side_effect=OSError("test-intake-only")
        with self.assertRaises(client.ClientError) as exc:
            client.submit_event(fixture())
        self.assertNotIn("test-intake-only",str(exc.exception))

    def test_invalid_events_and_searches_never_sent(self):
        one = fixture()
        for change in [dict(consent=False),dict(consent=1),dict(source_type="exam"),dict(q="  "),
                       dict(at=False),dict(at=float("nan")),dict(tokenizer="xyz"),dict(grade="yes"),
                       dict(after_ids=one["before_ids"]),dict(after_pieces=["incorrect"]),
                       dict(before_ids=[-1]),dict(rows=0),dict(model="test-search-only"),dict(total=2),
                       dict(block=4),dict(patch=one["patch"]*2),dict(after_stop=1),
                       dict(patch=[dict(one["patch"][0],index=51)]),
                       dict(patch=[dict(one["patch"][0],delta=.125)]),
                       dict(review=dict(verdict="pass",note=""))]:
            with self.subTest(change=change),self.assertRaises(client.ClientError):
                client.submit_event(dict(one,**change))
        for query in [dict(scope="model"),dict(offset=-1),dict(before="X"*97),dict(after=1),
                      dict(scope="example"),dict(endpoint="https://invalid.example")]:
            with self.assertRaises(client.ClientError):
                client.search_tokens(query)
        self.host.assert_not_called()

    def test_cli_check_without_key_and_schema_exports(self):
        del os.environ[client.INGEST_ENV]
        del os.environ[client.SEARCH_ENV]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"example.json"
            path.write_text(json.dumps(fixture()))
            out=StringIO()
            with redirect_stdout(out):
                self.assertEqual(client.main(["submit",str(path),"--check"]),0)
            self.assertEqual(json.loads(out.getvalue()),{"valid":True})
        self.assertEqual(set(client.INGEST_SCHEMA["required"]),set(fixture()))
        self.assertEqual(client.SEARCH_TOOL["parameters"],client.SEARCH_SCHEMA)
        self.host.assert_not_called()
