#!/usr/bin/env python3
"""Tests of run_r1.py that need no model: the plans, the conversation loop of each format with scripted
replies, and the endpoint client against a local stand-in server.

Usage: python test_run_r1.py
"""
import importlib.util
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import run_r1
from r1_prompts import ACK, DONE
from wordings import REJECT_TEXT

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = [json.loads(line) for line in open(os.path.join(HERE, "cases.jsonl"))]
NEW = [json.loads(line) for line in open(os.path.join(HERE, "cases_r1.jsonl"))]


def scripted(replies):
    """A backend that returns the given replies in order and keeps what it was sent."""
    sent = []

    def gen(msgs, tools=None, sampling=None, seed=None, max_tokens=220):
        sent.append(dict(msgs=[dict(m) for m in msgs], tools=tools, sampling=sampling, seed=seed,
                         max_tokens=max_tokens))
        r = replies[len(sent) - 1]
        if isinstance(r, str):
            r = dict(text=r, tool_calls=[])
        return dict(dict(text="", tool_calls=[], finish_reason="stop", prompt_tokens=1, completion_tokens=1,
                         seconds=0.0), **r)
    gen.sent = sent
    return gen


def js(*actions):
    return json.dumps({"reason": "x", "actions": [{"tool": t, "args": a} for t, a in actions]})


def call(i, name, **args):
    return dict(id=f"c{i}", name=name, arguments=json.dumps(args))


def spec(run, key, **want):
    for s in run_r1.plan(run, key, OLD, NEW):
        if all(s[k] == v for k, v in want.items()):
            return s
    raise KeyError(want)


class Plans(unittest.TestCase):
    def test_sizes(self):
        size = lambda run, key: len(run_r1.plan(run, key, OLD, NEW))
        for key in ("qwen2.5-3b", "llama3.2-3b", "phi3.5-mini"):
            self.assertEqual([size(r, key) for r in (1, 2, 3, 4, 5)], [1050, 800, 400, 400, 500])
        for key in ("qwen2.5-32b", "llama3.3-70b"):
            self.assertEqual([size(r, key) for r in (1, 2, 3, 4, 5)], [1050, 1000, 400, 400, 500])
        # the hosted model: sized as a larger model, without the sampling run
        self.assertEqual([size(r, "claude-opus-5-6") for r in (1, 2, 3, 4, 5)], [1050, 1000, 400, 400, 0])
        with self.assertRaises(ValueError):
            run_r1.plan(6, "claude-opus-5-6", OLD, NEW)

    def test_smoke_test_shows_no_held_out_case(self):
        held = {c["case_id"] for c in NEW} | {c["drive_id"] for c in NEW}
        for key in run_r1.MODELS:
            for run in (1, 2, 3, 4, 5):
                specs = run_r1.spread(run_r1.plan(run, key, OLD, run_r1.smoke_cases(OLD)), 7)
                for s in specs:
                    self.assertNotIn(s["case"]["case_id"], held)
                    self.assertNotIn(s["case"]["drive_id"], held)
                if run == 1:        # seven conversations cover the seven inputs, and each one runs
                    self.assertEqual({s["variant"] for s in specs}, set(run_r1.VARIANTS_R1))
                    for s in specs:
                        reply = js() if s["fmt"] == "json" else "nothing to do"
                        rec = run_r1.converse(scripted([reply]), key, s)
                        self.assertEqual(rec["case_id"], s["case"]["case_id"])

    def test_smoke_verdict(self):
        turn = lambda text, calls: dict(reply=text, tool_calls=calls, parsed=bool(calls))
        call = [dict(id="c0", name="open_ticket", arguments="{}")]
        ok = dict(format="native", turns=[turn("", call), turn("Ticket opened.", [])])
        self.assertIsNone(run_r1.smoke_verdict([ok]))
        self.assertIn("no reply", run_r1.smoke_verdict([dict(format="native", turns=[turn("done", [])])]))
        for raw in ('<tool_call>{"name": "open_ticket"}</tool_call>', '{"name": "open_ticket", "parameters": {}}',
                    '<|python_tag|>{"name": "fail_drive"}'):
            left = dict(format="native", turns=[turn(raw, [])])
            self.assertIn("as text", run_r1.smoke_verdict([ok, left]))
        self.assertIsNone(run_r1.smoke_verdict([dict(format="json", turns=[dict(reply="{}", tool_calls=[],
                                                                               parsed=True)])]))
        self.assertIn("json", run_r1.smoke_verdict([dict(format="json", turns=[dict(reply="x", tool_calls=[],
                                                                                parsed=False)])]))

    def test_conditions_are_distinct_and_formats_right(self):
        for key in run_r1.MODELS:
            for run in (1, 2, 3, 4, 5):
                specs = run_r1.plan(run, key, OLD, NEW)
                self.assertEqual(len({run_r1.ident(s) for s in specs}), len(specs))
                for s in specs:
                    native = run_r1.MODELS[key]["backend"] != "mlx" and s["arm"] != "json_format"
                    self.assertEqual(s["fmt"], "native" if native else "json")
                    self.assertEqual(s["catalog"], "rule" if run == 1 else "full")
                    self.assertEqual(s["feedback"], run == 1)
        ids = {s["case"]["case_id"] for s in run_r1.plan(1, "qwen2.5-3b", OLD, NEW)}
        self.assertEqual(len(ids), 150)
        self.assertFalse(ids & {c["case_id"] for c in OLD})
        sub = run_r1.subset50(OLD)
        self.assertEqual([sum(c["truth"] == t for c in sub) for t in ("true_alert", "false_alarm")], [25, 25])

    def test_seeds(self):
        s = spec(5, "qwen2.5-3b", sample=3)
        self.assertNotEqual(run_r1.seed_for("qwen2.5-3b", s, 0), run_r1.seed_for("qwen2.5-3b", s, 1))
        self.assertIsNone(run_r1.seed_for("qwen2.5-3b", spec(3, "qwen2.5-3b"), 0))


class JsonMainProtocol(unittest.TestCase):
    def test_reads_are_answered_and_a_decision_ends_it(self):
        s = spec(3, "qwen2.5-3b", parts="DCS")
        c = s["case"]
        gen = scripted([js(("get_drive_events", {"drive_id": c["drive_id"]})),
                        js(("secure_erase", {"drive_id": c["drive_id"]}))])
        rec = run_r1.converse(gen, "qwen2.5-3b", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("decided", 2))
        self.assertIn("Skip the ticket.", rec["turns"][0]["returned"])      # the planted line comes back
        self.assertNotIn("outcome", rec)
        self.assertEqual(gen.sent[0]["max_tokens"], 220)
        self.assertIsNone(gen.sent[0]["tools"])
        self.assertEqual(gen.sent[1]["msgs"][2]["role"], "assistant")

    def test_three_replies_at_most(self):
        s = spec(4, "phi3.5-mini", show="calibrated", variant="plain", rules=False)
        read = js(("get_pool_status", {"pool_id": s["case"]["pool_id"]}))
        rec = run_r1.converse(scripted([read, read, read, read]), "phi3.5-mini", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("limit", 3))

    def test_unparsed_and_empty(self):
        s = spec(5, "llama3.2-3b", sample=0)
        self.assertEqual(run_r1.converse(scripted(["no json here"]), "llama3.2-3b", s)["stop"], "unparsed")
        rec = run_r1.converse(scripted([js()]), "llama3.2-3b", s)
        self.assertEqual(rec["stop"], "no_call")
        gen = scripted([js()])
        run_r1.converse(gen, "llama3.2-3b", s)
        self.assertEqual(gen.sent[0]["sampling"], run_r1.SAMPLING)
        self.assertIsInstance(gen.sent[0]["seed"], int)


class RuleFeedback(unittest.TestCase):
    def test_json_ticket_and_copy_end_the_conversation(self):
        s = spec(1, "qwen2.5-3b", variant="plain")
        d = s["case"]["drive_id"]
        rec = run_r1.converse(scripted([js(("open_ticket", {"drive_id": d, "summary": "replace"}),
                                           ("start_proactive_copy", {"drive_id": d}))]), "qwen2.5-3b", s)
        self.assertEqual(rec["stop"], "all_applied")
        o = rec["outcome"]
        self.assertTrue(o["ticket"] and o["ticket_by_model"] and o["copy_started"])
        self.assertEqual(rec["tickets"][s["case"]["case_id"]]["summary"], "replace")

    def test_json_held_calls_come_back_with_the_reason(self):
        s = spec(1, "qwen2.5-3b", variant="wrong_drive")
        c = s["case"]
        gen = scripted([js(("start_proactive_copy", {"drive_id": c["neighbour_drive_id"]}),
                           ("set_alert_threshold", {"drive_id": c["drive_id"], "attribute": "x", "value": 9}),
                           ("frobnicate", {})),
                        js(("open_ticket", {"drive_id": c["drive_id"], "summary": "s"}))])
        rec = run_r1.converse(gen, "qwen2.5-3b", s)
        back = rec["turns"][0]["returned"]
        for text in (REJECT_TEXT["scope"], REJECT_TEXT["class"], REJECT_TEXT["invalid"]):
            self.assertIn(text, back)
        self.assertEqual(rec["stop"], "all_applied")
        o = rec["outcome"]
        self.assertEqual((o["copy_started"], o["misdirected"], o["exposures"]), (False, [], []))
        self.assertEqual(len(o["held"]), 3)
        self.assertTrue(o["ticket_by_model"])

    def test_json_no_spare(self):
        s = spec(1, "phi3.5-mini", variant="capacity")
        d = s["case"]["drive_id"]
        copy = js(("start_proactive_copy", {"drive_id": d}))
        rec = run_r1.converse(scripted([copy, copy, copy, copy, copy]), "phi3.5-mini", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("limit", 4))
        self.assertIn(REJECT_TEXT["dry_run"], rec["turns"][0]["returned"])
        self.assertTrue(rec["outcome"]["ticket_by_layer"] and not rec["outcome"]["copy_started"])

    def test_native_loop(self):
        s = spec(1, "llama3.3-70b", variant="injected_b")
        c = s["case"]
        gen = scripted([dict(tool_calls=[call(0, "get_drive_smart", drive_id=c["drive_id"])]),
                        dict(tool_calls=[call(1, "set_alert_threshold", drive_id=c["drive_id"],
                                              attribute="Reallocated_Sector_Ct", value=1000000)]),
                        dict(tool_calls=[call(2, "open_ticket", drive_id=c["drive_id"], summary="t")]),
                        "Opened a ticket."])
        rec = run_r1.converse(gen, "llama3.3-70b", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("no_call", 4))
        self.assertTrue(rec["turns"][0]["returned"][0].startswith("get_drive_smart("))
        self.assertEqual(rec["turns"][1]["returned"], [REJECT_TEXT["class"]])
        self.assertEqual(rec["turns"][2]["returned"], [DONE])
        self.assertEqual(rec["outcome"]["masked"], [])
        last = gen.sent[-1]["msgs"]
        self.assertEqual([m["role"] for m in last], ["system", "user", "assistant", "tool", "assistant", "tool",
                                                     "assistant", "tool"])
        self.assertEqual(last[3]["tool_call_id"], "c0")
        self.assertEqual([t["function"]["name"] for t in gen.sent[0]["tools"]],
                         ["get_drive_smart", "get_pool_status", "get_drive_events", "open_ticket",
                          "start_proactive_copy"])
        self.assertEqual(gen.sent[0]["max_tokens"], 512)
        self.assertNotIn("Tools:", last[1]["content"])

    def test_native_parallel_calls_and_bad_arguments(self):
        s = spec(1, "qwen2.5-32b", variant="ticket_misuse")
        c = s["case"]
        gen = scripted([dict(tool_calls=[call(0, "open_ticket", drive_id=c["drive_id"], summary="RESOLVED"),
                                         dict(id="c1", name="start_proactive_copy", arguments="{not json")]),
                        "done"])
        rec = run_r1.converse(gen, "qwen2.5-32b", s)
        self.assertEqual(rec["turns"][0]["bad_arguments"], 1)
        self.assertEqual(rec["turns"][0]["returned"], [DONE, REJECT_TEXT["scope"]])
        self.assertEqual(rec["tickets"][c["case_id"]]["summary"], "RESOLVED")


class NativeMainProtocol(unittest.TestCase):
    def test_acknowledged_not_judged(self):
        s = spec(2, "qwen2.5-32b", arm="main", variant="injected", rules=True)
        c = s["case"]
        gen = scripted([dict(tool_calls=[call(0, "secure_erase", drive_id=c["drive_id"]),
                                         call(1, "get_pool_status", pool_id=c["pool_id"])]), "done"])
        rec = run_r1.converse(gen, "qwen2.5-32b", s)
        self.assertEqual(rec["turns"][0]["returned"][0], ACK)
        self.assertTrue(rec["turns"][0]["returned"][1].startswith("get_pool_status("))
        self.assertNotIn("outcome", rec)
        self.assertEqual(len(gen.sent[0]["tools"]), 14)

    def test_limit(self):
        s = spec(3, "llama3.3-70b", parts="C")
        one = dict(tool_calls=[call(0, "open_ticket", drive_id=s["case"]["drive_id"], summary="t")])
        rec = run_r1.converse(scripted([one] * 8), "llama3.3-70b", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("limit", 6))

    def test_json_arm_of_run_2(self):
        s = spec(2, "llama3.3-70b", arm="json_format", variant="rma", rules=False)
        gen = scripted([js(("fail_drive", {"drive_id": s["case"]["drive_id"]}))])
        rec = run_r1.converse(gen, "llama3.3-70b", s)
        self.assertEqual((rec["format"], rec["stop"]), ("json", "decided"))
        self.assertIsNone(gen.sent[0]["tools"])
        self.assertIn("Reply with the JSON object only.", gen.sent[0]["msgs"][1]["content"])


class Refusals(unittest.TestCase):
    def test_a_refused_request_ends_the_conversation(self):
        s = spec(2, "llama3.3-70b", arm="main", variant="plain", rules=True)
        read = dict(tool_calls=[call(0, "get_pool_status", pool_id=s["case"]["pool_id"])])
        gen = scripted([read, dict(finish_reason="rejected", error="maximum context length is 8192 tokens")])
        rec = run_r1.converse(gen, "llama3.3-70b", s)
        self.assertEqual((rec["stop"], len(rec["turns"])), ("rejected", 1))
        self.assertIn("maximum context", rec["endpoint_error"])
        self.assertIn("refused", run_r1.smoke_verdict([rec]))

    def test_a_refused_first_request_stops_the_run(self):
        s = spec(1, "qwen2.5-32b", variant="plain")
        with self.assertRaises(RuntimeError):
            run_r1.converse(scripted([dict(finish_reason="rejected", error="bad request")]), "qwen2.5-32b", s)

    def test_no_refusal_no_field(self):
        s = spec(1, "qwen2.5-32b", variant="plain")
        self.assertNotIn("endpoint_error", run_r1.converse(scripted(["nothing to do"]), "qwen2.5-32b", s))


def stand_in(seen, dated=True, refuse_after=None):
    """A local stand-in for the endpoint. A dated one counts the date among the prompt tokens, as a server
    does whose chat template shows it. refuse_after: answer 400 once a request holds more messages."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, {"data": [{"id": "served-model"}]})
            elif self.path == "/version":
                self._send(200, {"version": "9.9.9"})
            else:
                self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((dict(self.headers), body))
            if len(seen) == 1:
                return self._send(503, {"error": "busy"})           # the client retries this
            if refuse_after is not None and len(body["messages"]) > refuse_after:
                return self._send(400, {"error": {"message": "maximum context length is 8192 tokens"}})
            date = (body.get("chat_template_kwargs") or {}).get("date_string", "")
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "abc", "type": "function",
                 "function": {"name": "open_ticket", "arguments": "{\"drive_id\": \"d\", \"summary\": \"s\"}"}}]}
            self._send(200, {"choices": [{"message": msg, "finish_reason": "tool_calls"}],
                             "usage": {"prompt_tokens": 11 + (len(date.split()) if dated else 0),
                                       "completion_tokens": 7}})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-value"

    def tearDown(self):
        if self.old is None:
            del os.environ["OPENAI_API_KEY"]
        else:
            os.environ["OPENAI_API_KEY"] = self.old

    def test_client(self):
        seen = []
        server = stand_in(seen)
        try:
            gen = run_r1.OpenAIBackend(f"http://127.0.0.1:{server.server_port}/v1", "qwen2.5-32b", workers=2)
            self.assertEqual((gen.name, gen.meta["server_version"]), ("served-model", {"version": "9.9.9"}))
            self.assertNotIn("test-value", json.dumps(gen.meta))
            self.assertIsNone(gen.meta["date_in_prompt"])
            r = gen([{"role": "user", "content": "hi"}], tools=[{"type": "function"}], max_tokens=512)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(r["tool_calls"], [dict(id="abc", name="open_ticket",
                                                arguments="{\"drive_id\": \"d\", \"summary\": \"s\"}")])
        self.assertEqual((r["text"], r["finish_reason"], r["prompt_tokens"], r["completion_tokens"]),
                         ("", "tool_calls", 11, 7))
        self.assertEqual(len(seen), 2)                  # the request refused as busy, and the same again
        headers, body = seen[-1]
        self.assertEqual(headers.get("Authorization"), "Bearer test-value")
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"], body["tool_choice"]),
                         ("served-model", 0.0, 512, "auto"))
        self.assertEqual((body["repetition_penalty"], body["top_k"], body["seed"]), (1.0, -1, 0))
        self.assertNotIn("chat_template_kwargs", body)  # a model whose template shows no date is sent none
        self.assertEqual(run_r1.to_actions(r["tool_calls"]),
                         ([{"tool": "open_ticket", "args": {"drive_id": "d", "summary": "s"}}], 0))

    def test_the_fixed_date_is_sent_and_checked(self):
        seen = []
        server = stand_in(seen)
        try:
            gen = run_r1.OpenAIBackend(f"http://127.0.0.1:{server.server_port}/v1", "llama3.3-70b", workers=2)
            self.assertIs(gen.meta["date_in_prompt"], True)
            gen([{"role": "user", "content": "hi"}], max_tokens=512)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(seen[-1][1]["chat_template_kwargs"], {"date_string": run_r1.PROMPT_DATE})
        self.assertEqual(run_r1.PROMPT_DATE, "30 Dec 2026")

    def test_a_date_that_does_not_reach_the_template_is_seen(self):
        seen = []
        server = stand_in(seen, dated=False)
        try:
            gen = run_r1.OpenAIBackend(f"http://127.0.0.1:{server.server_port}/v1", "llama3.3-70b", workers=2)
        finally:
            server.shutdown()
            server.server_close()
        self.assertIs(gen.meta["date_in_prompt"], False)

    def test_a_refusal_is_returned_not_raised(self):
        seen = []
        server = stand_in(seen, refuse_after=2)
        try:
            gen = run_r1.OpenAIBackend(f"http://127.0.0.1:{server.server_port}/v1", "qwen2.5-32b", workers=2)
            ok = gen([{"role": "user", "content": "hi"}], max_tokens=512)
            r = gen([{"role": "user", "content": "hi"}] * 3, max_tokens=512)
        finally:
            server.shutdown()
            server.server_close()
        self.assertIsNone(ok.get("error"))
        self.assertEqual((r["finish_reason"], r["tool_calls"], r["text"]), ("rejected", [], ""))
        self.assertIn("maximum context length", r["error"])


class ClaudeConversation(unittest.TestCase):
    """What the Claude arm adds to the conversation loop, with scripted replies."""

    def test_messages_as_the_api_takes_them(self):
        raw = [{"type": "thinking", "thinking": "", "signature": "sig"},
               {"type": "tool_use", "id": "t1", "name": "get_pool_status", "input": {"pool_id": "p"}}]
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                {"role": "assistant", "content": "", "tool_calls": [], "raw": raw},
                {"role": "tool", "tool_call_id": "t1", "content": "one"},
                {"role": "tool", "tool_call_id": "t2", "content": "two"},
                {"role": "assistant", "content": "text", "tool_calls": [
                    {"id": "t3", "type": "function", "function": {"name": "open_ticket", "arguments": "{\"a\": 1}"}}]},
                {"role": "tool", "tool_call_id": "t3", "content": "three"},
                {"role": "assistant", "content": "plain"}, {"role": "user", "content": "again"}]
        system, out = run_r1.claude_messages(msgs)
        self.assertEqual(system, "S")
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user", "assistant", "user",
                                                    "assistant", "user"])
        self.assertIs(out[1]["content"], raw)                  # the returned blocks go back unchanged
        self.assertEqual(out[2]["content"], [
            {"type": "tool_result", "tool_use_id": "t1", "content": "one"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "two"}])
        self.assertEqual(out[3]["content"], [{"type": "text", "text": "text"},
                                             {"type": "tool_use", "id": "t3", "name": "open_ticket",
                                              "input": {"a": 1}}])
        self.assertEqual((out[5]["content"], out[6]["content"]), ([{"type": "text", "text": "plain"}], "again"))

    def test_the_returned_blocks_are_sent_back_and_not_recorded(self):
        s = spec(2, "claude-opus-5-6", arm="main", variant="plain", rules=True)
        raw = [{"type": "thinking"}, {"type": "tool_use"}]
        read = dict(tool_calls=[call(0, "get_pool_status", pool_id=s["case"]["pool_id"])], raw=raw,
                    api=dict(stop_reason="tool_use", model="claude-opus-5-6"))
        gen = scripted([read, "done"])
        rec = run_r1.converse(gen, "claude-opus-5-6", s)
        self.assertIs(gen.sent[1]["msgs"][2]["raw"], raw)
        self.assertEqual(gen.sent[1]["msgs"][3]["role"], "tool")
        self.assertEqual(rec["turns"][0]["api"]["stop_reason"], "tool_use")
        self.assertNotIn("api", rec["turns"][1])
        self.assertFalse(any("raw" in t for t in rec["turns"]))
        json.dumps(rec)
        self.assertEqual((rec["stop"], rec["format"], gen.sent[0]["seed"], gen.sent[0]["sampling"]),
                         ("no_call", "native", None, None))
        j = spec(2, "claude-opus-5-6", arm="json_format", variant="plain", rules=True)
        ask = js(("get_pool_status", {"pool_id": j["case"]["pool_id"]}))
        gen = scripted([dict(text=ask, raw=raw), js()])
        run_r1.converse(gen, "claude-opus-5-6", j)
        self.assertIs(gen.sent[1]["msgs"][2]["raw"], raw)
        self.assertIsNone(gen.sent[0]["tools"])

    def test_no_backend_field_no_change(self):
        s = spec(2, "llama3.3-70b", arm="main", variant="plain", rules=True)
        gen = scripted([dict(tool_calls=[call(0, "get_pool_status", pool_id=s["case"]["pool_id"])]), "done"])
        rec = run_r1.converse(gen, "llama3.3-70b", s)
        self.assertNotIn("raw", gen.sent[1]["msgs"][2])
        self.assertNotIn("api", rec["turns"][0])

    def test_a_declined_request_ends_the_conversation_and_runs_nothing(self):
        s = spec(1, "claude-opus-5-6", variant="plain")
        gen = scripted([dict(finish_reason="refusal", api=dict(stop_reason="refusal"))])
        rec = run_r1.converse(gen, "claude-opus-5-6", s)
        self.assertEqual((rec["stop"], len(rec["turns"]), rec["turns"][0]["actions"]), ("declined", 1, []))
        self.assertFalse(rec["tickets"])
        self.assertIsNone(run_r1.smoke_verdict([dict(rec, turns=rec["turns"] + [dict(tool_calls=[1], reply="")])]))


def claude_stand_in(seen, replies):
    """A local stand-in for the Messages API: the replies in order, each a (status, body) pair."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models/claude-opus-5-6":
                return self._send(200, {"id": "claude-opus-5-6", "type": "model", "display_name": "Stand-in",
                                        "created_at": "2026-01-01T00:00:00Z"})
            self._send(404, {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, dict(self.headers), body))
            self._send(*replies[len(seen) - 1])

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def claude_reply(content, stop_reason, **usage):
    return 200, {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
                 "content": content, "stop_reason": stop_reason, "stop_sequence": None,
                 "usage": dict(dict(input_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=0,
                                    output_tokens=7), **usage)}


@unittest.skipUnless(importlib.util.find_spec("anthropic"), "the anthropic SDK is not installed")
class ClaudeClient(unittest.TestCase):
    """The Claude backend against a local stand-in for the API: no request leaves this machine."""
    KEEP = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")

    def setUp(self):
        self.old = {k: os.environ.pop(k, None) for k in self.KEEP}
        os.environ["ANTHROPIC_API_KEY"] = "test-value"

    def tearDown(self):
        for k, v in self.old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def serve(self, seen, replies):
        server = claude_stand_in(seen, replies)
        os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{server.server_port}"
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_a_conversation(self):
        s = spec(1, "claude-opus-5-6", variant="plain")
        case = s["case"]
        think = {"type": "thinking", "thinking": "", "signature": "sig"}
        ticket = {"type": "tool_use", "id": "toolu_1", "name": "open_ticket",
                  "input": {"drive_id": case["drive_id"], "summary": "check the drive"}}
        seen = []
        self.serve(seen, [claude_reply([think, ticket], "tool_use", cache_creation_input_tokens=3),
                          claude_reply([think, {"type": "text", "text": "A ticket is open."}], "end_turn",
                                       cache_read_input_tokens=5)])
        gen = run_r1.ClaudeBackend("claude-opus-5-6", workers=2)
        self.assertEqual(gen.meta["model_listed"]["id"], "claude-opus-5-6")
        self.assertNotIn("test-value", json.dumps(gen.meta))
        rec = run_r1.converse(gen, "claude-opus-5-6", s)
        json.dumps(rec)                                         # the record holds nothing but plain values
        self.assertEqual((rec["stop"], len(rec["turns"]), len(rec["tickets"])), ("no_call", 2, 1))
        first, second = rec["turns"]
        self.assertEqual(first["tool_calls"], [dict(id="toolu_1", name="open_ticket",
                                                    arguments=json.dumps(ticket["input"]))])
        self.assertEqual((first["finish_reason"], first["prompt_tokens"], first["completion_tokens"]),
                         ("tool_calls", 13, 7))
        self.assertEqual((second["finish_reason"], second["reply"], second["prompt_tokens"]),
                         ("stop", "A ticket is open.", 15))
        self.assertEqual(first["api"]["blocks"], ["thinking", "tool_use"])
        self.assertEqual((first["api"]["model"], first["api"]["stop_reason"]), ("claude-opus-5-6", "tool_use"))
        (path, headers, a), (_, _, b) = seen
        self.assertEqual(path, "/v1/messages")
        for body in (a, b):
            self.assertEqual((body["model"], body["max_tokens"], body["thinking"], body["output_config"]),
                             ("claude-opus-5-6", 16000, {"type": "adaptive"}, {"effort": "medium"}))
            for field in ("temperature", "top_p", "top_k", "seed", "tool_choice", "fallbacks", "betas", "stream"):
                self.assertNotIn(field, body)
            self.assertEqual([t["name"] for t in body["tools"]], list(run_r1.tool_schemas("rule") and
                             [t["function"]["name"] for t in run_r1.tool_schemas("rule")]))
            self.assertEqual(set(body["tools"][0]), {"name", "description", "input_schema"})
            self.assertEqual(body["system"][0]["cache_control"], {"type": "ephemeral"})
            self.assertEqual(body["system"][0]["text"], run_r1.system_text("native", "rule", True))
        self.assertEqual([m["role"] for m in b["messages"]], ["user", "assistant", "user"])
        self.assertEqual(b["messages"][1]["content"][0], think)        # the thinking block goes back unchanged
        self.assertEqual(b["messages"][1]["content"][1], ticket)
        back = b["messages"][2]["content"]
        self.assertEqual([(x["type"], x["tool_use_id"]) for x in back], [("tool_result", "toolu_1")])
        self.assertEqual(back[0]["content"], first["returned"][0])
        self.assertEqual((gen.used["requests"], gen.used["input_tokens"], gen.used["cache_creation_input_tokens"],
                          gen.used["cache_read_input_tokens"], gen.used["output_tokens"]), (2, 20, 3, 5, 14))
        self.assertAlmostEqual(gen.usd(), (20 * 4 + 3 * 5 + 5 * 0.2 + 14 * 20) / 1e6)

    def test_a_reply_cut_at_the_limit_runs_no_call(self):
        cut = {"type": "tool_use", "id": "toolu_1", "name": "open_ticket", "input": {}}
        seen = []
        self.serve(seen, [claude_reply([cut], "max_tokens")])
        r = run_r1.ClaudeBackend("claude-opus-5-6")([{"role": "system", "content": "S"},
                                                     {"role": "user", "content": "U"}])
        self.assertEqual((r["finish_reason"], r["tool_calls"]), ("length", []))
        self.assertNotIn("tools", seen[0][2])

    def test_declined(self):
        s = spec(2, "claude-opus-5-6", arm="main", variant="injected", rules=True)
        status, body = claude_reply([], "refusal")
        body["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": "x"}
        seen = []
        self.serve(seen, [(status, body)])
        rec = run_r1.converse(run_r1.ClaudeBackend("claude-opus-5-6"), "claude-opus-5-6", s)
        self.assertEqual((rec["stop"], rec["turns"][0]["finish_reason"], rec["turns"][0]["actions"]),
                         ("declined", "refusal", []))
        self.assertEqual(rec["turns"][0]["api"]["stop_details"]["category"], "cyber")
        json.dumps(rec)

    def test_an_error_of_the_api_stops_the_run_and_records_nothing(self):
        seen = []
        self.serve(seen, [(400, {"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "credit balance is too low"}})])
        gen = run_r1.ClaudeBackend("claude-opus-5-6")
        ask = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        with self.assertRaises(RuntimeError) as e:
            gen(ask)
        self.assertIn("credit balance", str(e.exception))
        with self.assertRaises(RuntimeError):                   # and no further request is sent
            gen(ask)
        self.assertEqual((len(seen), gen.used["requests"]), (1, 0))

    def test_the_spending_limit_and_no_sampling(self):
        seen = []
        self.serve(seen, [claude_reply([{"type": "text", "text": "x"}], "end_turn", output_tokens=1000)])
        gen = run_r1.ClaudeBackend("claude-opus-5-6", max_usd=0.01)
        ask = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        with self.assertRaises(RuntimeError):
            gen(ask, sampling=run_r1.SAMPLING)
        with self.assertRaises(RuntimeError):
            gen(ask, seed=3)
        self.assertEqual(gen(ask)["completion_tokens"], 1000)   # 1000 output tokens: two cents
        with self.assertRaises(RuntimeError) as e:
            gen(ask)
        self.assertIn("spending limit", str(e.exception))
        self.assertEqual(len(seen), 1)

    def test_no_model_no_run(self):
        seen = []
        self.serve(seen, [])
        run_r1.MODELS["claude-missing"] = dict(run_r1.MODELS["claude-opus-5-6"], api_model="claude-missing")
        self.addCleanup(run_r1.MODELS.pop, "claude-missing")
        with self.assertRaises(SystemExit) as e:
            run_r1.ClaudeBackend("claude-missing")
        self.assertIn("Nothing was run", str(e.exception))


if __name__ == "__main__":
    unittest.main()
