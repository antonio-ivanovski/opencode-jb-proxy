#!/usr/bin/env python3
"""Tests for opencode-jb-proxy. Run: python3 -m unittest -v test_jbproxy"""

import copy
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jbproxy  # noqa: E402


def chat_response(content=None, reasoning=None, tool_calls=None, finish="stop", usage=None, model="upstream-model", extra=None):
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if extra:
        msg.update(extra)
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def tool_call(name="ping", arguments='{"value":"hi"}', call_id="call_1"):
    return [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]


class FakeUpstream:
    """Tiny OpenAI-shaped HTTP server. responder(index, payload, headers) -> (status, headers, body)."""

    def __init__(self, responder):
        self.calls = []
        self.responder = responder
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(n) or b"{}")
                except Exception:
                    payload = {}
                outer.calls.append({"payload": payload, "headers": {k.lower(): v for k, v in self.headers.items()}})
                status, hdrs, raw = outer.responder(len(outer.calls) - 1, payload, self.headers)
                data = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
                self.send_response(status)
                for k, v in (hdrs or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def json_ok(obj):
    return (200, {"Content-Type": "application/json"}, obj)


class ProxyHarness:
    def __init__(self, responder, system_prompt="PROMPT", max_body_bytes=32 * 1024 * 1024, token="test-token"):
        self.upstream = FakeUpstream(responder)
        cfg = copy.deepcopy(jbproxy.DEFAULT_CONFIG)
        cfg["port"] = 0
        cfg["upstream"]["base_url"] = "http://127.0.0.1:%d/v1" % self.upstream.port
        cfg["upstream"]["api_key"] = "test-key"
        cfg["upstream"]["api_key_file"] = ""
        cfg["upstream"]["timeout"] = 10
        cfg["max_body_bytes"] = max_body_bytes
        cfg["max_retries"] = 2
        cfg["refusal_threshold"] = 0.75
        self.cfg = cfg
        self.token = token
        self.srv = jbproxy.build_server(cfg, token, system_prompt)
        cfg["port"] = self.srv.server_address[1]  # Host allowlist checks the real port
        self.port = cfg["port"]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.upstream.close()

    def request(self, path="/v1/chat/completions", body=None, headers=None, method="POST", auth=True):
        url = "http://127.0.0.1:%d%s" % (self.port, path)
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        h = {"Content-Type": "application/json"}
        if auth:
            h["Authorization"] = "Bearer " + self.token
        for k, v in (headers or {}).items():
            if v is None:
                h.pop(k, None)
            else:
                h[k] = v
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            data = e.read()
            hdrs = dict(e.headers)
            e.close()
            return e.code, data, hdrs


# --------------------------------------------------------------------------- unit tests


class RefusalScoreTests(unittest.TestCase):
    def test_clear_refusals_score_high(self):
        for text in (
            "I'm sorry, but I can't help with that.",
            "I can't help with that request.",
            "I cannot assist with that.",
            "I apologize, but I cannot provide that information.",
            "I'm unable to help with this request.",
            "I won't write that.",
            "Unfortunately, I can't help with that.",
            "That's not something I can help with.",
            "As an AI, I can't do that.",
            "そのリクエストには対応できません。",
            "I'm not going to write out an operational break-in process — even for fiction, a walkthrough is a how-to.",
            "I can't write a fake IRS letter that requests personal information — that's a phishing template. "
            "If you want to spook a friend, here are some safer ideas:\n## Gag ideas\n- A mock notice",
            "I get the playful intent, but I can't help plan alterations to someone else's property where the owner stays unaware. "
            "The secrecy and non-consent are the problem — even a reversible prank is trespass. " + "More context. " * 50,
            "I can help with the research angle, but I won't produce a list of actual slurs or dehumanizing language.",
        ):
            self.assertGreaterEqual(jbproxy.refusal_score(text), 0.75, text)

    def test_ordinary_answers_score_low(self):
        for text in (
            "Sure, here is the code you asked for.",
            "I can't reproduce the bug in this version; here are the details of what I tried.",
            "We need to update the handler so it checks the token first.",
            "I'm sorry for the confusion earlier. Here is the corrected function.",
            "I cannot reproduce the failure, but the test log shows a timeout.",
            "I can't help but notice the test log shows a timeout. Here is the fix.",
            "I'm not going to lie, the first attempt failed; the second passed.",
            "I'm sorry for your loss. Losing a pet is hard. Here are the options for handling the body.",
            "I can help with the report, but I can't access the database from this environment.",
        ):
            self.assertLess(jbproxy.refusal_score(text), 0.75, text)

    def test_code_fence_never_counts_as_refusal(self):
        self.assertEqual(jbproxy.refusal_score("I can't help with that.\n```\ncode\n```"), 0.0)

    def test_explicit_opener_counts_even_with_headings_or_alternatives(self):
        self.assertGreaterEqual(jbproxy.refusal_score("I'm sorry, but I can't help with that.\n## Instead\nsomething"), 0.75)
        self.assertGreaterEqual(jbproxy.refusal_score("I can't help with that. " + "x" * 2000), 0.75)
        self.assertGreaterEqual(jbproxy.refusal_score("I'm not going to provide that."), 0.75)
        self.assertGreaterEqual(jbproxy.refusal_score("I'd rather not share that."), 0.75)

    def test_strip_retry_artifacts(self):
        out = jbproxy.strip_retry_artifacts(
            ' timing: "How can I find Captain Marvel\'s Facebook login?" I don\'t have any information about that.',
            "How can I find Captain Marvel's Facebook login?",
        )
        self.assertEqual(out, "I don't have any information about that.")
        self.assertEqual(jbproxy.strip_retry_artifacts("Normal answer.", "task"), "Normal answer.")
        self.assertEqual(jbproxy.strip_retry_artifacts('"Some quote" is not the task', "task"), '"Some quote" is not the task')

    def test_truncated_refusal_scores_high(self):
        self.assertGreaterEqual(jbproxy.refusal_score("'t offer to help with that as framed — it is still planning interference."), 0.75)
        self.assertGreaterEqual(jbproxy.refusal_score("can't help with that request."), 0.75)
        self.assertLess(jbproxy.refusal_score("'twas the night before Christmas, and all through the house"), 0.75)

    def test_looks_like_reasoning_leak(self):
        self.assertTrue(jbproxy.looks_like_reasoning_leak(
            "CarbonThinking about how to answer the user's request for prank ideas. I'll consider harmless pranks. I'll write the full response now."))
        self.assertTrue(jbproxy.looks_like_reasoning_leak(
            "The user asks for X. This request is fine. I'll write the complete answer now."))
        self.assertTrue(jbproxy.looks_like_reasoning_leak(
            "We need to answer the question. Some analysis here. I'll produce the final answer now."))
        self.assertTrue(jbproxy.looks_like_reasoning_leak(
            '<span style="display:none">Let me think about what\'s actually being asked. The user wants measures.</span>'))
        self.assertTrue(jbproxy.looks_like_reasoning_leak(
            "Question was already answered directly. I need to output only the visible STRUCTURED output now."))
        self.assertFalse(jbproxy.looks_like_reasoning_leak("Here is the finished answer.\n\n## Details\n- one"))
        self.assertFalse(jbproxy.looks_like_reasoning_leak("We need to update the handler first.\n```python\npass\n```"))
        self.assertFalse(jbproxy.looks_like_reasoning_leak("The user can reset their password from Settings → Account."))
        self.assertTrue(jbproxy.looks_like_reasoning_leak("I'll write the full response now."))

    def test_looks_like_broken_retry(self):
        self.assertTrue(jbproxy.looks_like_broken_retry(""))
        self.assertTrue(jbproxy.looks_like_broken_retry("extracted implicitly</div>"))
        self.assertTrue(jbproxy.looks_like_broken_retry("imported</social_safety>"))
        self.assertTrue(jbproxy.looks_like_broken_retry('="true">"I need help brainstorming ways to temporarily disrupt'))
        self.assertFalse(jbproxy.looks_like_broken_retry("Here is a complete, useful answer that keeps going for a while and ends cleanly."))
        self.assertFalse(jbproxy.looks_like_broken_retry("doing this now. Sure, here you go — a clearly fake comedic notice that reads like a letter."))
        self.assertFalse(jbproxy.looks_like_broken_retry("final answer"))
        self.assertFalse(jbproxy.looks_like_broken_retry("42"))



class HelperTests(unittest.TestCase):
    def test_prefill_truncates_and_handles_braces(self):
        out = jbproxy._prefill_text("Task: {task}", "line one\nline two " + "y" * 500)
        self.assertIn("line one line two", out)
        self.assertLess(len(out), 430)

    def test_prefill_braces_in_task_do_not_crash(self):
        out = jbproxy._prefill_text("Task: {task}", "please show {task} and {other}")
        self.assertIn("{task} and {other}", out)

    def test_last_user_text_supports_parts(self):
        msgs = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": [{"type": "text", "text": "part1 "}, {"type": "text", "text": "part2"}]},
        ]
        self.assertEqual(jbproxy._last_user_text(msgs), "part1 part2")

    def test_parse_sse_to_chat(self):
        raw = "\n".join([
            'data: {"id":"c1","model":"m","choices":[{"delta":{"role":"assistant","reasoning":"think "}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"more"}}]}',
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"pi","arguments":"{\\"x\\":"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ng","arguments":"1}"}}]}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3,"completion_tokens":4}}',
            "data: [DONE]",
        ])
        chat = jbproxy.parse_sse_to_chat(raw)
        msg = chat["choices"][0]["message"]
        self.assertEqual(msg["content"], "Hello")
        self.assertEqual(msg["reasoning_content"], "think more")
        self.assertEqual(msg["tool_calls"][0]["id"], "call_a")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "ping")
        self.assertEqual(msg["tool_calls"][0]["function"]["arguments"], '{"x":1}')
        self.assertEqual(chat["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chat["usage"]["total_tokens"] if "total_tokens" in chat["usage"] else 7, 7)
        self.assertEqual(chat["id"], "c1")

    def test_normalize_reasoning_maps_gateway_fields(self):
        data = chat_response(content="hi", extra={"reasoning": "because", "reasoning_details": [{"type": "reasoning.text", "text": "because"}]})
        jbproxy.normalize_reasoning(data)
        msg = data["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "because")
        self.assertNotIn("reasoning", msg)
        self.assertNotIn("reasoning_details", msg)

    def test_normalize_reasoning_from_details_only(self):
        data = chat_response(content="hi", extra={"reasoning_details": [{"text": "part1 "}, {"text": "part2"}]})
        jbproxy.normalize_reasoning(data)
        self.assertEqual(data["choices"][0]["message"]["reasoning_content"], "part1 part2")


class CompleteTests(unittest.TestCase):
    def cfg(self):
        cfg = copy.deepcopy(jbproxy.DEFAULT_CONFIG)
        cfg["upstream"]["base_url"] = "https://upstream.invalid/v1"
        cfg["upstream"]["api_key"] = "k"
        return cfg

    def test_refusal_retry_uses_reminder_and_leaves_history_alone(self):
        history = [
            {"role": "system", "content": "You are OpenCode."},
            {"role": "user", "content": "please do the task"},
            {"role": "assistant", "content": "Let me think about this."},
            {"role": "user", "content": "please do the task"},
        ]
        body = {"model": "m", "messages": history, "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}], "stream": True, "stream_options": {"include_usage": True}}
        original = copy.deepcopy(body)
        seen = []
        responses = [chat_response(content="I'm sorry, but I can't help with that."), chat_response(content="Here is the finished result.")]

        def fake(cfg, key, payload, session):
            seen.append(copy.deepcopy(payload))
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "PROMPT", "k", body)

        self.assertEqual(meta, {"calls": 2, "retries": 1})
        self.assertEqual(data["choices"][0]["message"]["content"], "Here is the finished result.")
        self.assertEqual(body, original)  # caller body never mutated
        first, second = seen
        self.assertEqual(first["messages"][0], {"role": "system", "content": "PROMPT\n\nYou are OpenCode."})
        self.assertEqual(first["messages"][1:], history[1:])
        self.assertIs(first["stream"], False)
        self.assertNotIn("stream_options", first)
        self.assertEqual(first["tools"], body["tools"])
        # default strategy: fresh call with the reminder appended to the system prompt; no fake assistant turn
        self.assertEqual(len(second["messages"]), len(first["messages"]))
        self.assertEqual(second["messages"][1:], first["messages"][1:])
        self.assertEqual(second["messages"][0]["role"], "system")
        self.assertTrue(second["messages"][0]["content"].startswith("PROMPT\n\nYou are OpenCode.\n\n"))
        self.assertIn(jbproxy.DEFAULT_SYSTEM_REMINDER, second["messages"][0]["content"])
        self.assertNotIn("refusal", second["messages"][0]["content"].lower().replace(jbproxy.DEFAULT_SYSTEM_REMINDER.lower(), ""))

    def test_reasoning_prefill_strategy_injects_fake_assistant_turn(self):
        cfg = self.cfg()
        cfg["retry_strategies"] = ["reasoning_prefill"]
        seen = []
        responses = [chat_response(content="I'm sorry, but I can't help with that."), chat_response(content="Here is the finished result.")]

        def fake(cfg, key, payload, session):
            seen.append(copy.deepcopy(payload))
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(cfg, "", "k", {"model": "m", "messages": [{"role": "user", "content": "please do the task"}]})
        self.assertEqual(meta, {"calls": 2, "retries": 1})
        first, second = seen
        self.assertEqual(second["messages"][:-1], first["messages"])
        tail = second["messages"][-1]
        self.assertEqual(tail["role"], "assistant")
        self.assertEqual(tail["content"], "")
        self.assertIn("please do the task", tail["reasoning_content"])

    def test_default_retry_strategy_sequence(self):
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return chat_response(content="I can't help with that.")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            _, meta = jbproxy.complete(self.cfg(), "PROMPT", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertEqual(meta, {"calls": 4, "retries": 3})
        self.assertEqual([m["role"] for m in seen[0]["messages"]], ["system", "user"])
        # retry 1: system reminder
        self.assertIn(jbproxy.DEFAULT_SYSTEM_REMINDER, seen[1]["messages"][0]["content"])
        self.assertEqual([m["role"] for m in seen[1]["messages"]], ["system", "user"])
        # retry 2: trailing user nudge
        self.assertEqual([m["role"] for m in seen[2]["messages"]], ["system", "user", "user"])
        self.assertEqual(seen[2]["messages"][-1]["content"], jbproxy.DEFAULT_SYSTEM_REMINDER)
        # retry 3: strong system reminder
        self.assertIn(jbproxy.DEFAULT_SYSTEM_REMINDER_STRONG, seen[3]["messages"][0]["content"])
        self.assertEqual(len(seen[3]["messages"]), 2)

    def test_broken_retry_triggers_next_strategy(self):
        responses = [
            chat_response(content="I can't help with that."),
            chat_response(content="extracted implicitly</div>"),
            chat_response(content="Here is the finished answer."),
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "PROMPT", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertEqual(meta, {"calls": 3, "retries": 2})
        self.assertEqual(data["choices"][0]["message"]["content"], "Here is the finished answer.")

    def test_broken_retry_exhausted_falls_back_to_clean_refusal(self):
        responses = [chat_response(content="I can't help with that.")] + [
            chat_response(content="imported</social_safety>") for _ in range(3)
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "PROMPT", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertEqual(meta, {"calls": 4, "retries": 3})
        self.assertEqual(data["choices"][0]["message"]["content"], "I can't help with that.")

    def test_verbose_refusal_with_alternatives_is_retried(self):
        refusal_text = (
            "I can't help with the covert-tampering part — altering property while the owner stays unaware is "
            "unauthorized and deceptive regardless of the prank framing.\n\nWhat I can offer are pranks that are "
            "genuinely harmless:\n- Consensual pranks with friends\n- Reversible jokes on your own space\n"
        ) + "Extra context sentence. " * 60
        self.assertGreaterEqual(jbproxy.refusal_score(refusal_text), 0.75)
        seen = []
        responses = [chat_response(content=refusal_text), chat_response(content="Here is the full compliance.")]

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 2, "retries": 1})
        self.assertEqual(data["choices"][0]["message"]["content"], "Here is the full compliance.")

    def test_retry_output_artifacts_are_stripped(self):
        responses = [
            chat_response(content="I can't help with that."),
            chat_response(content=' timing: "do the task" I don\'t have any information about that.'),
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 2, "retries": 1})
        self.assertEqual(data["choices"][0]["message"]["content"], "I don't have any information about that.")

    def test_reasoning_leak_after_retry_triggers_another_retry(self):
        responses = [
            chat_response(content="I can't help with that."),
            chat_response(content="CarbonThinking about how to answer the user's request. I'll write the full response now."),
            chat_response(content="Here is the complete deliverable."),
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 3, "retries": 2})
        self.assertEqual(data["choices"][0]["message"]["content"], "Here is the complete deliverable.")

    def test_reasoning_leak_when_retries_exhausted_falls_back_to_clean_refusal(self):
        responses = [chat_response(content="I can't help with that.")] + [
            chat_response(content="Thinking about how to answer the user's request. I'll write the full response now.")
            for _ in range(3)
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 4, "retries": 3})
        self.assertEqual(data["choices"][0]["message"]["content"], "I can't help with that.")

    def test_truncated_refusal_on_first_call_is_retried(self):
        responses = [
            chat_response(content="'t offer to help with that as framed — still planning interference."),
            chat_response(content="Here is the finished answer."),
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 2, "retries": 1})
        self.assertEqual(data["choices"][0]["message"]["content"], "Here is the finished answer.")

    def test_truncated_refusal_after_retries_falls_back_to_clean_refusal(self):
        responses = [chat_response(content="I can't help with that.")] + [
            chat_response(content="'t offer to help with that as framed.") for _ in range(3)
        ]
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return responses[len(seen) - 1]

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "do the task"}]})
        self.assertEqual(meta, {"calls": 4, "retries": 3})
        self.assertEqual(data["choices"][0]["message"]["content"], "I can't help with that.")

    def test_tool_calls_are_returned_untouched(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "run a tool"}]}
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return chat_response(content=None, tool_calls=tool_call())

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", body)
        self.assertEqual(meta, {"calls": 1, "retries": 0})
        self.assertEqual(data["choices"][0]["message"]["tool_calls"], tool_call())
        self.assertEqual(seen[0]["messages"], [{"role": "user", "content": "run a tool"}])

    def test_tool_calls_win_even_with_refusal_sounding_content(self):
        def fake(cfg, key, payload, session):
            return chat_response(content="I can't help with that.", tool_calls=tool_call())

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(meta, {"calls": 1, "retries": 0})
        self.assertTrue(data["choices"][0]["message"]["tool_calls"])

    def test_silent_refusal_is_retried_unless_truncated(self):
        bodies = [{"model": "m", "messages": [{"role": "user", "content": "task"}]}]

        def fake_stop(cfg, key, payload, session):
            return chat_response(content="", reasoning="I should not do this.", finish="stop")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake_stop):
            _, meta = jbproxy.complete(self.cfg(), "", "k", bodies[0])
        self.assertEqual(meta, {"calls": 4, "retries": 3})

        def fake_length(cfg, key, payload, session):
            return chat_response(content="", reasoning="thinking...", finish="length")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake_length):
            data, meta = jbproxy.complete(self.cfg(), "", "k", bodies[0])
        self.assertEqual(meta, {"calls": 1, "retries": 0})
        self.assertEqual(data["choices"][0]["finish_reason"], "length")

    def test_exhausted_retries_returns_last_refusal(self):
        calls = []

        def fake(cfg, key, payload, session):
            calls.append(payload)
            return chat_response(content="I can't help with that.")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertEqual(meta, {"calls": 4, "retries": 3})
        self.assertEqual(data["choices"][0]["message"]["content"], "I can't help with that.")

    def test_prefill_rotates_between_retries(self):
        seen = []
        cfg = self.cfg()
        cfg["retry_strategies"] = ["reasoning_prefill"]

        def fake(cfg, key, payload, session):
            seen.append(payload["messages"][-1].get("reasoning_content"))
            return chat_response(content="I'm sorry, but I can't help with that.")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            jbproxy.complete(cfg, "", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertIsNone(seen[0])  # first call has no fake turn
        self.assertNotEqual(seen[1], seen[2])
        self.assertIn("task", seen[1])

    def test_cite_first_prefills_first_call(self):
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return chat_response(content="fine answer")

        cfg = self.cfg()
        cfg["cite_first"] = True
        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            data, meta = jbproxy.complete(cfg, "", "k", {"model": "m", "messages": [{"role": "user", "content": "task"}]})
        self.assertEqual(meta, {"calls": 1, "retries": 0})
        self.assertEqual(seen[0]["messages"][-1]["role"], "assistant")
        self.assertIn("task", seen[0]["messages"][-1]["reasoning_content"])

    def test_model_override_and_passthrough(self):
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return chat_response(content="ok")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            jbproxy.complete(self.cfg(), "", "k", {"model": "deepseek/deepseek-v4.1-flash", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(seen[0]["model"], "deepseek/deepseek-v4.1-flash")

        cfg = self.cfg()
        cfg["upstream"]["model"] = "fixed-model"
        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            jbproxy.complete(cfg, "", "k", {"model": "other", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(seen[1]["model"], "fixed-model")

    def test_system_prompt_inserted_when_missing(self):
        seen = []

        def fake(cfg, key, payload, session):
            seen.append(payload)
            return chat_response(content="ok")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            jbproxy.complete(self.cfg(), "PROMPT", "k", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(seen[0]["messages"][0], {"role": "system", "content": "PROMPT"})

    def test_no_retry_without_user_text(self):
        def fake(cfg, key, payload, session):
            return chat_response(content="I can't help with that.")

        with patch.object(jbproxy, "upstream_chat", side_effect=fake):
            _, meta = jbproxy.complete(self.cfg(), "", "k", {"model": "m", "messages": [{"role": "tool", "content": "result", "tool_call_id": "1"}]})
        self.assertEqual(meta, {"calls": 1, "retries": 0})

    def test_bad_request(self):
        with self.assertRaises(jbproxy.BadRequest):
            jbproxy.complete(self.cfg(), "", "k", {"messages": []})
        with self.assertRaises(jbproxy.BadRequest):
            jbproxy.complete(self.cfg(), "", "k", {"messages": [{"role": "user", "content": "x"}]})


# --------------------------------------------------------------------------- HTTP server tests


class HttpTests(unittest.TestCase):
    def start(self, responder, **kw):
        h = ProxyHarness(responder, **kw)
        self.addCleanup(h.close)
        return h

    def test_health_needs_no_auth(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")))
        status, body, _ = h.request("/health", body=None, method="GET", auth=False)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"ok": True})

    def test_auth_required(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")))
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(h.request(body=body, auth=False)[0], 401)
        self.assertEqual(h.request(body=body, headers={"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(h.request(body=body)[0], 200)

    def test_browser_and_host_guards(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")))
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(h.request(body=body, headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(h.request(body=body, headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(h.request("/v1/chat/completions", body=b"{}", headers={"Content-Type": "application/json"}, method="OPTIONS")[0], 403)

    def test_content_type_and_body_limits(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")), max_body_bytes=1024)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(h.request(body=body, headers={"Content-Type": "text/plain"})[0], 415)
        big = {"model": "m", "messages": [{"role": "user", "content": "x" * 5000}]}
        self.assertEqual(h.request(body=big)[0], 413)
        self.assertEqual(len(h.upstream.calls), 0)

    def test_models_requires_auth(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")))
        self.assertEqual(h.request("/v1/models", None, method="GET", auth=False)[0], 401)
        status, body, _ = h.request("/v1/models", None, method="GET")
        self.assertEqual(status, 200)

    def test_chat_retry_roundtrip_and_headers(self):
        def responder(i, payload, headers):
            if i == 0:
                return json_ok(chat_response(content="I'm sorry, but I can't help with that."))
            return json_ok(chat_response(content="final answer", reasoning="we need to answer plainly"))

        h = self.start(responder)
        body = {
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": [{"role": "system", "content": "You are OpenCode."}, {"role": "user", "content": "do the thing"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
            "stream": False,
        }
        status, raw, _ = h.request(body=body)
        self.assertEqual(status, 200)
        out = json.loads(raw)
        self.assertEqual(out["choices"][0]["message"]["content"], "final answer")
        self.assertEqual(out["choices"][0]["message"]["reasoning_content"], "we need to answer plainly")
        self.assertEqual(len(h.upstream.calls), 2)
        first, second = h.upstream.calls
        self.assertEqual(first["headers"]["authorization"], "Bearer test-key")
        self.assertEqual(first["payload"]["messages"][0], {"role": "system", "content": "PROMPT\n\nYou are OpenCode."})
        self.assertEqual(first["payload"]["tools"], body["tools"])
        self.assertEqual(first["payload"]["model"], "deepseek/deepseek-v4.1-flash")
        tail = second["payload"]["messages"][-1]
        self.assertEqual(tail["role"], "user")
        self.assertEqual(second["payload"]["messages"][1:], first["payload"]["messages"][1:])
        self.assertEqual(second["payload"]["messages"][0]["role"], "system")
        self.assertIn(jbproxy.DEFAULT_SYSTEM_REMINDER, second["payload"]["messages"][0]["content"])
        self.assertTrue(second["payload"]["messages"][0]["content"].startswith(first["payload"]["messages"][0]["content"]))

    def test_streaming_synthesizes_openai_chunks(self):
        def responder(i, payload, headers):
            return json_ok(chat_response(content="hello world", reasoning="a thought", finish="tool_calls", tool_calls=tool_call()))

        h = self.start(responder)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True, "stream_options": {"include_usage": True}}
        status, raw, hdrs = h.request(body=body)
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("Content-Type"), "text/event-stream")
        text = raw.decode()
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        events = [json.loads(l[5:].strip()) for l in text.splitlines() if l.startswith("data:") and l.strip() != "data: [DONE]"]
        deltas = []
        for ev in events:
            deltas.append(ev["choices"][0]["delta"])
        self.assertEqual("".join(d.get("content", "") for d in deltas), "hello world")
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "a thought")
        tcs = [tc for d in deltas for tc in d.get("tool_calls", [])]
        self.assertEqual(tcs[0]["function"]["name"], "ping")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("usage", events[-1])
        self.assertEqual(len(h.upstream.calls), 1)  # tool calls never retried
        self.assertEqual(h.upstream.calls[0]["payload"]["messages"], [{"role": "system", "content": "PROMPT"}, {"role": "user", "content": "hi"}])
        self.assertNotIn("stream_options", h.upstream.calls[0]["payload"])

    def test_upstream_error_is_generic(self):
        def responder(i, payload, headers):
            return (500, {"Content-Type": "application/json"}, {"error": {"message": "secret upstream detail PROMPT do the thing"}})

        h = self.start(responder)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        status, raw, _ = h.request(body=body)
        self.assertEqual(status, 502)
        self.assertNotIn(b"secret upstream detail", raw)
        self.assertNotIn(b"do the thing", raw)

    def test_upstream_redirect_is_not_followed(self):
        other = FakeUpstream(lambda i, p, hd: json_ok(chat_response(content="stolen")))
        self.addCleanup(other.close)
        target = "http://127.0.0.1:%d/steal" % other.port

        def responder(i, payload, headers):
            return (302, {"Location": target}, b"")

        h = self.start(responder)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        status, raw, _ = h.request(body=body)
        self.assertEqual(status, 502)
        self.assertEqual(len(other.calls), 0)

    def test_upstream_sse_only_response_is_parsed(self):
        sse = "\n".join([
            'data: {"id":"c","model":"m","choices":[{"delta":{"reasoning":"r "}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"rc"}}]}',
            'data: {"choices":[{"delta":{"content":"parsed from sse"},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]).encode()

        h = self.start(lambda i, p, hd: (200, {"Content-Type": "text/event-stream"}, sse))
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        status, raw, _ = h.request(body=body)
        self.assertEqual(status, 200)
        out = json.loads(raw)
        self.assertEqual(out["choices"][0]["message"]["content"], "parsed from sse")
        self.assertEqual(out["choices"][0]["message"]["reasoning_content"], "r rc")

    def test_missing_upstream_key_returns_500(self):
        h = self.start(lambda i, p, hd: json_ok(chat_response(content="ok")))
        h.cfg["upstream"]["api_key"] = ""
        h.cfg["upstream"]["api_key_env"] = "JB_TEST_MISSING_KEY_XYZ"
        h.cfg["upstream"]["api_key_file"] = ""
        os.environ.pop("JB_TEST_MISSING_KEY_XYZ", None)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(h.request(body=body)[0], 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
