"""Hermetic tests for retem-wire v0.4.0 capabilities (no live network/SSH)."""
from __future__ import annotations

import http.server
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from harness import cli, pod, routing, scout
from harness.proxy import OpenRouterGuardProxy
from harness.report import format_state_stats_markdown


# --- 1. Pod profiles -------------------------------------------------------

def test_resolve_pod_profile_and_unknown():
    assert pod.resolve_pod_profile("cpu-bounty")["forbid_gpu"] is True
    assert pod.resolve_pod_profile("gpu-foundry")["forbid_gpu"] is False
    with pytest.raises(ValueError):
        pod.resolve_pod_profile("does-not-exist")


def _fake_ssh(gpu_output=""):
    def _ssh(host, command, *, check=True, timeout=60):
        stdout = ""
        if "nvidia-smi -L" in command:
            stdout = gpu_output
        elif "df -BG" in command:
            stdout = "Filesystem 1G-blocks Used Available\n/dev/sda1 100G 10G 90G\n"
        elif "/proc/meminfo" in command:
            stdout = "16777216\n"
        elif ".env" in command:
            stdout = "missing\n"
        return subprocess.CompletedProcess(args=["ssh", host, command],
                                           returncode=0, stdout=stdout, stderr="")
    return _ssh


def test_forbid_gpu_refuses_preflight_and_launch(monkeypatch):
    monkeypatch.delenv("BOUNTY_ALLOW_GPU_HUNT", raising=False)
    monkeypatch.setattr(pod, "_ssh", _fake_ssh("GPU 0: NVIDIA H100\n"))
    assert pod.preflight("u@h", "/w", profile="cpu-bounty") == 2
    assert pod.launch("u@h", "/w", "sess", ["echo", "hi"],
                      profile="cpu-bounty") == 2


def test_forbid_gpu_env_override(monkeypatch):
    monkeypatch.setenv("BOUNTY_ALLOW_GPU_HUNT", "1")
    monkeypatch.setattr(pod, "_ssh", _fake_ssh("GPU 0: NVIDIA H100\n"))
    ok, out = pod.check_forbid_gpu("u@h")
    assert ok is True
    assert "H100" in out


def test_cpu_preflight_passes_without_hf_token(monkeypatch):
    monkeypatch.delenv("BOUNTY_ALLOW_GPU_HUNT", raising=False)
    monkeypatch.setattr(pod, "_ssh", _fake_ssh(""))
    assert pod.preflight("u@h", "/w", profile="cpu-bounty") == 0


def test_cpu_supervisor_omits_vram_stagger_keeps_stall():
    script = pod.build_supervisor_script("/w", ["echo", "hi"], profile="cpu-bounty")
    assert "nvidia-smi --query-gpu=memory.free" not in script
    assert "STALL DETECTED" in script
    assert "AGE" in script


def test_cli_pod_profile_dispatch(monkeypatch):
    calls = []

    def fake_preflight(host, workdir, *args, **kwargs):
        calls.append(kwargs.get("profile", "missing"))
        return 0

    monkeypatch.setattr(pod, "preflight", fake_preflight)
    assert cli.main(["pod", "--profile", "cpu-bounty", "preflight",
                     "--host", "u@h", "--workdir", "/w"]) == 0
    assert cli.main(["pod", "preflight", "--profile", "cpu-bounty",
                     "--host", "u@h", "--workdir", "/w"]) == 0
    assert calls == ["cpu-bounty", "cpu-bounty"]


# --- 2. reasoning.effort normalization ------------------------------------

def test_normalize_high_drops_top_level_and_conflicting_max_tokens():
    payload = {"model": "openai/x", "reasoning_effort": "high",
               "reasoning": {"max_tokens": 999}}
    routing.normalize_reasoning_effort(payload, upstream_mode="openrouter")
    assert payload["reasoning"] == {"effort": "high"}
    assert "reasoning_effort" not in payload
    assert "max_tokens" not in payload["reasoning"]


def test_apply_provider_routing_normalizes_effort():
    body = json.dumps({"model": "openrouter/openai/x", "reasoning_effort": "minimal",
                       "reasoning": {"max_tokens": 500}, "messages": []}).encode()
    out = routing.apply_provider_routing(body, "/v1/chat/completions")
    payload = json.loads(out)
    assert payload.get("reasoning") == {"effort": "low"}
    assert "reasoning_effort" not in payload
    assert "max_tokens" not in payload["reasoning"]


def test_normalize_none_openrouter_and_llamacpp():
    payload = {"model": "x", "reasoning_effort": "none", "max_tokens": 100}
    routing.normalize_reasoning_effort(payload, upstream_mode="openrouter")
    assert payload["reasoning"] == {"enabled": False}
    assert "reasoning_effort" not in payload

    local = {"model": "x", "reasoning_effort": "none"}
    routing.normalize_reasoning_effort(local, local_upstream=True,
                                       upstream_mode="llamacpp")
    assert local["chat_template_kwargs"] == {"enable_thinking": False,
                                             "thinking": False}
    assert local["reasoning_budget"] == 0


def test_normalize_medium_vllm_numeric_budget():
    payload = {"model": "x", "reasoning_effort": "medium"}
    routing.normalize_reasoning_effort(payload, local_upstream=True,
                                       upstream_mode="vllm")
    assert payload["reasoning"] == {"max_tokens": 1536}


# --- 3. OpenRouter FinOps HTTP 402 circuit breaker ------------------------

def test_proxy_402_circuit_breaker():
    class Upstream(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.dumps({"error": {"message": "payment required"}}).encode()
            self.send_response(402)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    proxy = None
    try:
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        proxy = OpenRouterGuardProxy(
            lambda: None,
            upstream_url=f"http://127.0.0.1:{upstream.server_port}",
        )
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()
        req = urllib.request.Request(
            f"http://{proxy.server_address[0]}:{proxy.server_address[1]}/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 402
        assert proxy._blocked_reason == "upstream_payment_required_402"
        assert "upstream_payment_required_402" in [b.get("reason") for b in proxy._blocked]
        assert proxy.stop_event.is_set() is True
    finally:
        if proxy is not None:
            proxy.shutdown()
            proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


# --- 4. stats --by-tag -----------------------------------------------------

def _make_run(state_dir: Path, name: str, task: dict):
    run_dir = state_dir / "runs" / name
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(json.dumps({
        "task_id": name, "status": "success", "exit_code": 0,
        "duration_sec": 1.0, "model": "test/model", "cost_usd": 0.01,
    }), encoding="utf-8")
    (run_dir / "task.json").write_text(json.dumps(task), encoding="utf-8")


def test_stats_by_tag_markdown_and_cli(tmp_path):
    _make_run(tmp_path, "run-one", {"tags": ["bounty"]})
    _make_run(tmp_path, "run-two", {"tag": "paper-a"})
    _make_run(tmp_path, "run-three", {})
    md = format_state_stats_markdown(tmp_path, by_tag=True)
    assert "# Live State Directory Stats (by Tag)" in md
    for row in ("| bounty |", "| paper-a |", "| untagged |", "| ALL |"):
        assert row in md
    assert cli.main(["stats", "--state-dir", str(tmp_path), "--by-tag"]) == 0


# --- 5. scout --------------------------------------------------------------

def _write_tail_repo(tmp_path: Path) -> tuple[Path, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    lines = [f"line_{i} = {i}" for i in range(1, 21)]
    target_line = "bottom_half_marker = 'unique-verbatim-quote-value'"
    lines[17] = target_line  # line 18 of 20 (bottom 50%)
    (tmp_path / "a.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path, target_line


def test_scout_queries_and_tail_proof(tmp_path):
    (tmp_path / "a.py").write_text("alpha\nbeta\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("hello\n", encoding="utf-8")

    results = scout.execute_readonly_queries(tmp_path, [
        {"op": "read", "path": "a.py"},
        {"op": "grep", "pattern": "beta", "path": "a.py"},
        {"op": "list_dir", "path": "sub"},
    ])
    assert len(results) == 3
    assert all("error" not in item for item in results)
    escaped = scout.execute_readonly_queries(
        tmp_path, [{"op": "read", "path": "../outside"}])
    assert len(escaped) == 1
    assert "path escapes repo_dir" in escaped[0].get("error", "")

    sub, target_line = _write_tail_repo(tmp_path / "tailrepo")

    assert scout.enforce_file_coverage([], ["a.py"]) == ["a.py"]
    assert scout.enforce_file_coverage(["a.py"], ["a.py"]) == []

    top_quote = "line_3 = 3"
    bad = scout.verify_tail_proof_quotes({"a.py": top_quote}, sub, ["a.py"])
    assert bad, "top-half quote must fail tail proof"
    good = scout.verify_tail_proof_quotes({"a.py": target_line}, sub, ["a.py"])
    assert good == []

    packet = {
        "verdict": "SAFE",
        "audited_files": ["a.py"],
        "tail_proof_quotes": {"a.py": target_line},
    }
    verified = scout.verify_scout_packet(packet, sub, ["a.py"])
    assert verified["passed"] is True
    assert verified["verdict"] == "SAFE"


def test_scout_fast_safe_zero_cost(tmp_path):
    (tmp_path / "README.md").write_text("# Just docs\nSome text.\n", encoding="utf-8")
    res = scout.run_scout(tmp_path, ["README.md"])
    assert res["verdict"] == "SAFE"
    assert res["rounds"] == 0
    assert res["cost_usd"] == 0.0


def test_scout_multiturn_local_llm(tmp_path):
    lines = [f"line_{i} = {i}" for i in range(1, 21)]
    target_line = "bottom_half_marker = 'unique-verbatim-quote-value'"
    lines[17] = target_line
    (tmp_path / "code.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    calls = {"n": 0}

    class ChatHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            calls["n"] += 1
            if calls["n"] == 1:
                content = json.dumps({"queries": [{"op": "read", "path": "code.py"}]})
            else:
                content = json.dumps({
                    "verdict": "SAFE",
                    "audited_files": ["code.py"],
                    "tail_proof_quotes": {"code.py": target_line},
                    "findings": [],
                })
            body = json.dumps({
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
    try:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        try:
            res = scout.run_scout(
                tmp_path,
                ["code.py"],
                fast_safe=False,
                upstream_url=f"http://127.0.0.1:{server.server_port}",
                model="test/model",
                max_rounds=3,
            )
        finally:
            monkeypatch.undo()
    finally:
        server.shutdown()
        server.server_close()

    assert res["passed"] is True
    assert res["verdict"] == "SAFE"
    assert calls["n"] >= 2
