import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from harness.cli import _build_parser
from harness.proxy import openrouter_proxy
from harness.routing import apply_provider_routing


class _Tracer:
    def __init__(self):
        self.spans = []

    def record_span(self, name, **kwargs):
        self.spans.append(name)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_serve_parser_accepts_modes_and_think_tokens():
    parser = _build_parser()
    args = parser.parse_args(["serve", "--upstream-mode", "sglang", "--max-think-tokens", "256"])
    assert (args.upstream_mode, args.max_think_tokens) == ("sglang", 256)
    args = parser.parse_args(["serve", "--upstream-mode", "llamacpp", "--max-think-tokens", "0"])
    assert (args.upstream_mode, args.max_think_tokens) == ("llamacpp", 0)


def test_apply_provider_routing_injects_thinking_controls():
    body = json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
    routed = json.loads(
        apply_provider_routing(
            body,
            "/v1/chat/completions",
            default_model="test-model",
            upstream_mode="sglang",
            reasoning_max_tokens=512,
        )
    )
    assert routed["chat_template_kwargs"] == {"thinking_budget": 512, "thinking_level": "low"}
    routed = json.loads(
        apply_provider_routing(
            body,
            "/v1/chat/completions",
            default_model="test-model",
            upstream_mode="llamacpp",
            reasoning_max_tokens=0,
        )
    )
    assert routed["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    assert routed["reasoning_budget"] == 0


def _start_upstream(deltas, sent):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or "0"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta in deltas:
                sent[0] += 1
                chunk = {"id": "gen-test", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                try:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.005)
            try:
                end = {"id": "gen-test", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(end) + "\n\ndata: [DONE]\n\n").encode())
                self.wfile.flush()
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _run_stream(deltas, max_think_tokens):
    sent = [0]
    upstream = _start_upstream(deltas, sent)
    tracer = _Tracer()
    try:
        with openrouter_proxy(
            lambda: None,
            upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
            default_model="test-model",
            max_think_tokens=max_think_tokens,
            tracer=tracer,
        ) as proxy:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
            body = json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True})
            conn.request("POST", "/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
            conn.close()
            return status, raw, proxy.summary(), tracer.spans, sent
    finally:
        upstream.shutdown()
        upstream.server_close()


def _finish_reasons(raw):
    reasons = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        for choice in obj.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason"):
                reasons.append(choice["finish_reason"])
    return reasons


def test_sse_overthink_inline_think_breaks_and_records_span():
    deltas = [{"content": "<think>still ruminating forever... "}] + [
        {"content": "still ruminating forever... "} for _ in range(39)
    ]
    status, raw, summary, spans, sent = _run_stream(deltas, 12)
    assert status == 200 and "</think>" in raw and "[DONE]" in raw
    assert "length" in _finish_reasons(raw) and sent[0] < 40
    assert summary["overthink_breaks"] == 1
    assert "guard.overthink_circuit_breaker" in spans


def test_sse_overthink_reasoning_content_breaks():
    deltas = [{"reasoning_content": "still ruminating forever... "} for _ in range(40)]
    status, raw, summary, spans, sent = _run_stream(deltas, 10)
    assert status == 200 and summary["overthink_breaks"] == 1
    assert "length" in _finish_reasons(raw) and sent[0] < 40
    assert "guard.overthink_circuit_breaker" in spans


def test_sse_healthy_think_answer_is_not_broken():
    deltas = [{"content": "<think>ok</think>"}, {"content": "final answer"}]
    status, raw, summary, spans, sent = _run_stream(deltas, 50)
    assert status == 200 and summary["overthink_breaks"] == 0
    assert "final answer" in raw and "length" not in _finish_reasons(raw)
    assert "guard.overthink_circuit_breaker" not in spans
