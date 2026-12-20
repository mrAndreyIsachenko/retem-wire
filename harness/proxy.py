"""OpenRouter guard proxy.

Ported from `.tools/opencode_guard.py`: a local HTTP proxy between the
OpenCode CLI and OpenRouter that gates dispatch, runs AST preflight and
duplicate-tool-call loop detection on the payload, applies provider routing,
and tracks per-turn cost / generation ids / provider health.
"""

import ast
import http.server
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Collection, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path

from .guards import (
    EGRESS_COMPACT_TRIGGER_BYTES,
    MAX_EGRESS_PAYLOAD_BYTES,
    check_allowed_files_syntax,
    check_cot_and_slop_integrity,
    check_egress_payload,
    check_readonly_sql_tool_calls,
    collect_baseline_phi_tokens,
    collect_python_top_symbols,
    compact_context_window,
    compact_stale_reads,
    DEFAULT_KV_CACHE_WRITE_READ_RATIO,
    detect_duplicate_tool_calls,
    detect_edit_oscillation,
    detect_zero_edit_read_stall,
    enforce_context_budget,
    inject_edit_failure_hints,
    inject_read_guard_hints,
    prune_noisy_tool_outputs,
    sql_equivalence_key,
    strip_stale_reasoning_blocks,
)
try:
    from .routing import MODEL_PROVIDER_PREFS
except ImportError:  # pragma: no cover - routing module without provider prefs table
    MODEL_PROVIDER_PREFS = ()
from .routing import ProviderHealthStore, apply_provider_routing, canonicalize_provider_slug
from .telemetry import HarnessTracer
from .anthropic_wire import (
    AnthropicSSEStreamAdapter,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    is_anthropic_count_tokens_path,
    is_anthropic_messages_path,
    openai_to_anthropic_response,
)

#: Built-in edit tools whose presence conflicts with bundled patch tools.
_CONFLICTING_EDIT_TOOLS = frozenset({'edit', 'write', 'multiedit', 'harness_multiedit', 'harness_apply_patch'})
_CONFLICTING_PATCH_TOOLS = frozenset({'patch', 'apply_patch'})


def _strip_conflicting_builtin_patch_tools(payload: dict) -> bool:
    """Drop bundled ``patch``/``apply_patch`` tools when built-in edit tools coexist.

    Returns True when ``payload['tools']`` was modified.
    """
    tools = payload.get('tools')
    if not isinstance(tools, list):
        return False
    names = set()
    for t in tools:
        if isinstance(t, dict):
            name = t.get('function', {}).get('name') if isinstance(t.get('function'), dict) else None
            name = name or t.get('name')
            if isinstance(name, str):
                names.add(name)
    if not (names & _CONFLICTING_EDIT_TOOLS and names & _CONFLICTING_PATCH_TOOLS):
        return False
    payload['tools'] = [
        t for t in tools
        if not (isinstance(t, dict)
                and ((t.get('function', {}).get('name') if isinstance(t.get('function'), dict) else None)
                     or t.get('name')) in _CONFLICTING_PATCH_TOOLS)
    ]
    return True

#: Read-only exploration tool names dropped on the last step / hard read-stall.
_READONLY_TOOL_NAMES = frozenset({'read', 'glob', 'grep', 'list', 'ls', 'webfetch', 'websearch'})
#: Mutating / final-answer tools that keep a narrowed tool set useful.
_MUTATING_TOOL_NAMES = frozenset({'edit', 'write', 'multiedit', 'harness_multiedit',
                                  'harness_apply_patch', 'submit'})


def _endpoint_kind_for(path: str) -> str | None:
    """Classify a request path as the chat-completions or responses endpoint."""
    stripped = (path or '').rstrip('/')
    if stripped.endswith('/chat/completions'):
        return 'chat'
    if stripped.endswith('/responses'):
        return 'responses'
    return None


_COMPACTION_PROMPT_RE = re.compile(
    r'\b(?:summarize|summary of|compaction|compact the conversation|'
    r'context handoff|handoff summary)\b', re.IGNORECASE)


def _is_compaction_summary_request(payload, path: str, headers) -> bool:
    """True for compaction / handoff summary requests on a chat-style endpoint."""
    endpoint_kind = _endpoint_kind_for(path)
    if endpoint_kind not in ('chat', 'responses'):
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get('tools') or 'response_format' in payload:
        return False
    if endpoint_kind == 'chat':
        items = payload.get('messages')
    else:
        items = payload.get('input')
        if not isinstance(items, list):
            return False
    if not isinstance(items, list) or len(items) < 3:
        return False
    if str(headers.get('X-Harness-Compaction') or '').strip() == '1':
        return True
    last = items[-1] if items else None
    if not isinstance(last, dict):
        return False
    content = last.get('content')
    if isinstance(content, list):
        content = ' '.join(
            part.get('text', '') for part in content if isinstance(part, dict))
    return bool(_COMPACTION_PROMPT_RE.search(str(content or '')))


def strip_provider_dollar_keys(obj):
    """Recursively remove ``$``-prefixed dict keys (provider metadata such as
    ``$schema`` / ``$FUNCTION_NAME`` / ``$defs``).

    String values are never modified, so shell snippets like ``echo $HOME``
    inside a ``command`` string survive. JSON string ``arguments`` inside
    ``tool_calls`` are parsed, stripped at all nesting levels and re-serialized.
    Returns ``obj`` (stripped in place).
    """
    if isinstance(obj, dict):
        calls = obj.get('tool_calls')
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
                    continue
                args = call['function'].get('arguments')
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                    except (UnicodeDecodeError, ValueError):
                        parsed = None
                    if isinstance(parsed, dict):
                        call['function']['arguments'] = json.dumps(
                            strip_provider_dollar_keys(parsed), separators=(',', ':'))
                elif isinstance(args, dict):
                    strip_provider_dollar_keys(args)
        for key in list(obj.keys()):
            if isinstance(key, str) and key.startswith('$'):
                del obj[key]
            else:
                strip_provider_dollar_keys(obj[key])
    elif isinstance(obj, list):
        for item in obj:
            strip_provider_dollar_keys(item)
    return obj


def _canonical_model_key(model: str | None) -> str:
    if not isinstance(model, str) or not model.strip():
        return ''
    m = model.strip()
    return m if m.startswith('openrouter/') else 'openrouter/' + m


def _payload_has_exec_tool(payload):
    if not isinstance(payload, dict):
        return False
    tools = payload.get('tools')
    if not isinstance(tools, list):
        return False
    for t in tools:
        if isinstance(t, dict):
            fn = t.get('function')
            name = fn.get('name') if isinstance(fn, dict) else None
            name = name or t.get('name')
            if isinstance(name, str) and name.lower() in {'bash', 'test'}:
                return True
    return False


#: Strict allowlist for static file-worker payloads. Any tool outside this
#: set forces full PHI canary egress checks even when the rest of the tool
#: set looks like a static file worker.
_STATIC_FILE_WORKER_TOOLS = frozenset({
    'read', 'edit', 'write', 'multiedit', 'apply_patch', 'grep', 'glob',
    'ls', 'list', 'todowrite', 'todoread', 'skill', 'question', 'lsp',
    'harness_multiedit', 'harness_apply_patch', 'submit',
})


def _payload_is_static_file_worker_only(payload) -> bool:
    """True iff every declared tool is in the static file-worker allowlist.

    Uses a strict allowlist instead of a capability denylist, so any
    unknown / MCP / SQL-backed tool disqualifies the payload.
    """
    if not isinstance(payload, dict):
        return False
    tools = payload.get('tools')
    if not isinstance(tools, list) or not tools:
        return False
    for t in tools:
        if not isinstance(t, dict):
            return False
        fn = t.get('function')
        name = fn.get('name') if isinstance(fn, dict) else None
        name = name or t.get('name')
        if not isinstance(name, str):
            return False
        n = name.lower()
        if not n or n not in _STATIC_FILE_WORKER_TOOLS:
            return False
    return True


#: Tool names whose arguments may carry file contents (and thus PHI).
_EDIT_TOOL_NAMES = frozenset({'edit', 'write', 'multiedit', 'apply_patch',
                               'harness_multiedit', 'harness_apply_patch'})
#: Argument keys holding a target file path.
_PATH_ARG_KEYS = ('filePath', 'file_path', 'path')
#: patchText header lines naming a target file.
_PATCH_FILE_HEADER_RE = re.compile(r'^\*\*\* (?:Update|Add) File: (.+)$', re.MULTILINE)


def _edit_arg_paths(args: dict) -> list[str]:
    """Target file paths named by one edit/write tool-call argument dict."""
    paths = []
    for key in _PATH_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value.strip())
    patch = args.get('patchText')
    if isinstance(patch, str):
        paths.extend(m.strip() for m in _PATCH_FILE_HEADER_RE.findall(patch))
    return paths


def _extract_allowed_edit_phi_tokens(payload, allowed_files) -> frozenset:
    """PHI canary tokens present in edit/write tool arguments that target
    one of ``allowed_files``.

    Static file workers legitimately edit protected files, so their tool
    arguments may echo PHI already present in those files. Reuses
    ``collect_baseline_phi_tokens`` on a temp dump of the argument JSON so
    the exact credential/SSN regexes stay in one place.
    """
    if not allowed_files or not isinstance(payload, Mapping):
        return frozenset()
    allowed_real = {os.path.realpath(str(p)) for p in allowed_files}
    messages = payload.get('messages')
    if not isinstance(messages, list):
        return frozenset()
    arg_texts = []

    def _consider(name, args):
        if not isinstance(args, dict):
            return
        if name.lower() not in _EDIT_TOOL_NAMES:
            return
        if any(os.path.realpath(p) in allowed_real
               for p in _edit_arg_paths(args)):
            arg_texts.append(json.dumps(args))

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        calls = msg.get('tool_calls')
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get('function') if isinstance(call.get('function'), dict) else {}
                name = fn.get('name') or call.get('name')
                if not isinstance(name, str):
                    continue
                args = fn.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (UnicodeDecodeError, ValueError):
                        args = None
                _consider(name, args)
        content = msg.get('content')
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'tool_use':
                    name = part.get('name')
                    if isinstance(name, str):
                        _consider(name, part.get('input'))
    if not isinstance(messages, list):
        return frozenset()
    tools = payload.get('tools')
    edit_capable = False
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            tname = tool.get('function', {}).get('name') if isinstance(tool.get('function'), dict) else None
            tname = tname or tool.get('name')
            if isinstance(tname, str) and tname.lower() in _EDIT_TOOL_NAMES:
                edit_capable = True
                break
    if edit_capable:
        # A static file worker's user prompt may specify NEW synthetic fixture
        # content (e.g. a fresh test SSN) before writing it to a protected
        # file. Allow plain user prompt text (excluding tool_result blocks),
        # while assistant/tool outputs must match baseline or allowed-file
        # edits and secret-only patterns still always block.
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get('role') != 'user':
                continue
            content = msg.get('content')
            if isinstance(content, str) and content:
                arg_texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if (isinstance(part, dict)
                            and part.get('type') != 'tool_result'
                            and isinstance(part.get('text'), str)):
                        arg_texts.append(part['text'])
    if not arg_texts:
        return frozenset()
    fd, tmp_name = tempfile.mkstemp(prefix='harness_edit_args.', suffix='.txt')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(arg_texts))
        return frozenset(collect_baseline_phi_tokens([tmp_name]))
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _narrow_tools_to_mutations_only(payload: dict) -> list[str]:
    """Drop read-only exploration tools from ``payload['tools']`` when at least
    one mutating/submit tool remains. Returns the removed tool names ([] when
    unchanged, e.g. no mutating tool would be left)."""
    tools = payload.get('tools')
    if not isinstance(tools, list):
        return []

    def _tool_name(t):
        if not isinstance(t, dict):
            return None
        name = t.get('function', {}).get('name') if isinstance(t.get('function'), dict) else None
        name = name or t.get('name')
        return name if isinstance(name, str) else None

    names = [_tool_name(t) for t in tools]
    if not any(name in _MUTATING_TOOL_NAMES for name in names):
        return []
    removed = [name for name in names if name in _READONLY_TOOL_NAMES]
    if not removed:
        return []
    payload['tools'] = [t for t in tools if _tool_name(t) not in _READONLY_TOOL_NAMES]
    return removed

OPENROUTER_UPSTREAM = 'https://openrouter.ai/api/v1'
GEN_ID_RE = re.compile(rb'"id"\s*:\s*"(gen-[A-Za-z0-9_-]+)"')
STREAM_COST_RE = re.compile(rb'"usage"\s*:\s*\{[^{}]*"cost"\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)')
PROMPT_TOKENS_RE = re.compile(rb'"(?:prompt_tokens|input_tokens)"\s*:\s*(\d+)')
COMPLETION_TOKENS_RE = re.compile(rb'"(?:completion_tokens|output_tokens)"\s*:\s*(\d+)')

_DEFAULT_LATENCY_THRESHOLD_SECONDS = 25.0
PROVIDER_LATENCY_THRESHOLD_SECONDS = 25.0
_DEFAULT_TTFT_TIMEOUT_SECONDS = 20.0
PROVIDER_TTFT_TIMEOUT_SECONDS = 20.0
_DEFAULT_STREAM_DURATION_THRESHOLD_SECONDS = 60.0
PROVIDER_STREAM_DURATION_THRESHOLD_SECONDS = 60.0
_DEFAULT_MIN_STREAM_TOK_PER_SEC = 8.0
PROVIDER_MIN_STREAM_TOK_PER_SEC = 8.0
_DEFAULT_MAX_STREAM_SECONDS = 95.0
PROVIDER_MAX_STREAM_SECONDS = 95.0


def _dual_patch_value(const_name, default):
    """Dual-patch precedence for tunable thresholds.

    If the harness.proxy global was overridden from its default, use it.
    Otherwise, if the legacy opencode_guard module carries a non-default
    value, prefer that (old tests monkeypatch the guard module).
    Otherwise fall back to the harness.proxy global.
    """
    current = globals().get(const_name, default)
    if current != default:
        return current
    og = sys.modules.get('opencode_guard')
    if og is not None:
        og_val = getattr(og, const_name, default)
        if og_val != default:
            return og_val
    return current


def _effective_latency_threshold():
    """Effective TTFT latency threshold, honoring both patch targets."""
    return _dual_patch_value('PROVIDER_LATENCY_THRESHOLD_SECONDS',
                             _DEFAULT_LATENCY_THRESHOLD_SECONDS)


def _effective_ttft_timeout():
    """Effective TTFT timeout, honoring both patch targets."""
    return _dual_patch_value('PROVIDER_TTFT_TIMEOUT_SECONDS',
                             _DEFAULT_TTFT_TIMEOUT_SECONDS)


def _effective_stream_duration_threshold():
    """Effective minimum stream duration before throughput checks."""
    return _dual_patch_value('PROVIDER_STREAM_DURATION_THRESHOLD_SECONDS',
                             _DEFAULT_STREAM_DURATION_THRESHOLD_SECONDS)


def _effective_min_stream_tps():
    """Effective minimum tokens-per-second for a healthy stream."""
    return _dual_patch_value('PROVIDER_MIN_STREAM_TOK_PER_SEC',
                             _DEFAULT_MIN_STREAM_TOK_PER_SEC)


def _effective_max_stream_seconds():
    """Effective hard wall-clock cap for a single SSE stream."""
    return _dual_patch_value('PROVIDER_MAX_STREAM_SECONDS',
                             _DEFAULT_MAX_STREAM_SECONDS)


class GuardError(Exception):
    pass


class _OverthinkStreamTracker:
    """Live SSE token budget guard for inline <think> tags and structured reasoning."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = int(max_tokens)
        self.think_chars = 0
        self.think_chunks = 0
        self.in_inline_think = False
        self.answer_started = False
        self._content_buf = ''

    @property
    def estimated_tokens(self) -> int:
        return max(self.think_chars // 4, self.think_chunks)

    def feed_sse_obj(self, obj) -> bool:
        if self.answer_started or not isinstance(obj, dict):
            return False
        choices = obj.get('choices')
        if not isinstance(choices, list):
            return False
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            delta = ch.get('delta')
            if not isinstance(delta, dict):
                continue
            if delta.get('tool_calls'):
                self.answer_started = True
                self.in_inline_think = False
                return False
            for field in ('reasoning', 'reasoning_content'):
                val = delta.get(field)
                if isinstance(val, str) and val:
                    self.think_chars += len(val)
                    self.think_chunks += 1
            content = delta.get('content')
            if isinstance(content, str) and content:
                self._content_buf += content
                if not self.in_inline_think:
                    stripped = self._content_buf.lstrip()
                    if stripped.startswith('<think>'):
                        self.in_inline_think = True
                        after_open = stripped[len('<think>'):]
                        close_idx = after_open.find('</think>')
                        if close_idx != -1:
                            self.think_chars += close_idx
                            self.think_chunks += 1
                            self.in_inline_think = False
                            self.answer_started = True
                            return False
                        self.think_chars += len(after_open)
                        self.think_chunks += 1
                        self._content_buf = after_open[-7:] if after_open else ''
                    elif stripped and not '<think>'.startswith(stripped):
                        self.answer_started = True
                        return False
                else:
                    close_idx = self._content_buf.find('</think>')
                    if close_idx != -1:
                        self.in_inline_think = False
                        self.answer_started = True
                        return False
                    self.think_chars += len(content)
                    self.think_chunks += 1
                    if len(self._content_buf) > 7:
                        self._content_buf = self._content_buf[-7:]
        if self.answer_started:
            return False
        if self.max_tokens <= 0:
            return self.think_chunks > 0
        return self.estimated_tokens > self.max_tokens


class OpenRouterGuardProxy(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, gate, *, upstream_url=OPENROUTER_UPSTREAM, request_timeout=300, default_model=None,
                 reasoning_max_tokens=None, allowed_files=None, health_store=None, tracer=None,
                 allowed_models: Iterable[str] | None = None, enforce_egress_guard: bool = False,
                 enforce_readonly_sql: bool = False, known_tables: Iterable[str] | None = None,
                 require_prior_inspect: bool = False, dbt_workspace: str | Path | None = None,
                 host: str = '127.0.0.1', port: int = 0,
                 upstream_mode: str = 'openrouter', fallback_teacher_model: str | None = None,
                 max_context_tokens: int | None = None,
                 sml_results_dir: str | Path | None = None,
                 max_steps: int | None = None,
                 max_think_tokens: int | None = None,
                 read_only_files: Iterable[str] | None = None,
                 sql_unique_keys: Mapping[str, Collection[str]] | None = None,
                 observation_archive_dir: str | Path | None = None):
        self.gate = gate
        self.upstream_url = upstream_url.rstrip('/')
        self.request_timeout = request_timeout
        self.default_model = default_model
        self.max_steps = max_steps
        self.max_think_tokens = max_think_tokens
        self.sql_unique_keys = sql_unique_keys
        self._rejected_fanout_sql_hashes: set[str] = set()
        self.reasoning_max_tokens = (
            reasoning_max_tokens if reasoning_max_tokens is not None else max_think_tokens
        )
        self.allowed_files = list(allowed_files or [])
        self.allowed_models = list(allowed_models) if allowed_models is not None else None
        self.enforce_egress_guard = bool(enforce_egress_guard)
        self.enforce_readonly_sql = bool(enforce_readonly_sql)
        self.read_only_files = list(read_only_files or [])
        self.baseline_phi_tokens = (frozenset() if self.enforce_readonly_sql
                                    else collect_baseline_phi_tokens(
                                        [*self.allowed_files, *self.read_only_files]))
        if known_tables is not None:
            self.known_tables: set[str] | None = {
                str(t).strip() for t in known_tables if str(t).strip()
            }
        elif dbt_workspace is not None:
            from .sandbox import _build_dbt_models_index

            sql_by_stem, _ = _build_dbt_models_index(
                Path(dbt_workspace),
                [Path(p) for p in self.allowed_files],
            )
            self.known_tables = set(sql_by_stem.keys()) if sql_by_stem else None
        else:
            self.known_tables = None
        self.require_prior_inspect = bool(require_prior_inspect)
        if upstream_mode not in ('openrouter', 'vllm', 'sglang', 'openai', 'llamacpp'):
            raise ValueError(f'unsupported upstream_mode: {upstream_mode!r}')
        self.upstream_mode = upstream_mode
        self.fallback_teacher_model = fallback_teacher_model
        self.max_context_tokens = max_context_tokens
        self.sml_results_dir = sml_results_dir
        self.baseline_symbols = collect_python_top_symbols(self.allowed_files)
        self.health_store = health_store
        self.tracer = tracer if tracer is not None else HarnessTracer()
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self.observation_archive_dir = (Path(observation_archive_dir)
                                        if observation_archive_dir is not None else None)
        self._session_tools_prefix: dict[tuple[str, str], list] = {}
        self._turn_count = 0
        self._dispatched = []
        self._blocked = []
        self._blocked_reason = None
        self._auth_bearer = None
        self._compacted_reads = 0
        self._edit_hints_injected = 0
        self._cot_slop_warnings = 0
        self._overthink_breaks = 0
        self.degraded_providers = (set(health_store.active_degraded())
                                   if health_store is not None else set())
        self.sticky_provider = (health_store.get_sticky(default_model)
                                if health_store is not None else None)
        self._sticky_by_model: dict[str, str] = {}
        if self.sticky_provider and self.default_model:
            self._sticky_by_model[_canonical_model_key(self.default_model)] = self.sticky_provider
        super().__init__((host, int(port)), _OpenRouterProxyHandler)

    @property
    def base_url(self):
        return f'http://{self.server_address[0]}:{self.server_address[1]}/api/v1'

    @property
    def auth_bearer(self):
        with self._lock:
            return self._auth_bearer

    @property
    def blocked_reason(self):
        with self._lock:
            return self._blocked_reason

    def reset_session(self, *, default_model: str | None = None,
                      max_steps: int | None = None) -> None:
        """Reset per-session turn and block state while preserving billing and sticky provider."""
        with self._lock:
            self._turn_count = 0
            self._blocked_reason = None
            self.stop_event.clear()
            self._session_tools_prefix.clear()
            self._rejected_fanout_sql_hashes.clear()
            if max_steps is not None:
                self.max_steps = max_steps
            if default_model is not None and (_canonical_model_key(default_model)
                                              != _canonical_model_key(self.default_model)):
                if self.sticky_provider and self.default_model:
                    self._sticky_by_model[_canonical_model_key(self.default_model)] = \
                        self.sticky_provider
                self.default_model = default_model
                new_key = _canonical_model_key(default_model)
                self.sticky_provider = (self._sticky_by_model.get(new_key)
                                        or (self.health_store.get_sticky(default_model)
                                            if self.health_store is not None else None))

    def summary(self):
        with self._lock:
            return {'dispatched_count': len(self._dispatched),
                    'blocked_count': len(self._blocked),
                    'blocked_reason': self._blocked_reason,
                    'dispatched': [dict(d) for d in self._dispatched],
                    'blocked': [dict(b) for b in self._blocked],
                    'spans': list(self.tracer.spans),
                    'compacted_reads': self._compacted_reads,
                    'edit_hints_injected': self._edit_hints_injected,
                    'cot_slop_warnings': self._cot_slop_warnings,
                    'overthink_breaks': self._overthink_breaks}

    def task_summaries(self) -> dict[str, dict]:
        with self._lock:
            dispatched = [dict(d) for d in self._dispatched]
            blocked = [dict(b) for b in self._blocked]

        grouped: dict[str, dict] = {}

        def _bucket(task_id: str) -> dict:
            if task_id not in grouped:
                grouped[task_id] = {
                    'request_count': 0,
                    'blocked_count': 0,
                    'api_cost_usd': 0.0,
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'started_at': None,
                    'finished_at': None,
                    'wall_clock_seconds': 0.0,
                    'sml_request_ids': [],
                }
            return grouped[task_id]

        def _update_window(bucket: dict, start_ts: float | None, end_ts: float | None) -> None:
            for ts in (start_ts, end_ts):
                if ts is None:
                    continue
                if bucket['started_at'] is None or ts < bucket['started_at']:
                    bucket['started_at'] = ts
                if bucket['finished_at'] is None or ts > bucket['finished_at']:
                    bucket['finished_at'] = ts

        for item in dispatched:
            task_id = item.get('task_id')
            if not task_id:
                continue
            bucket = _bucket(task_id)
            bucket['request_count'] += 1
            if item.get('sml_request_id'):
                bucket['sml_request_ids'].append(item['sml_request_id'])
            bucket['api_cost_usd'] += float(item.get('stream_cost') or 0.0)
            bucket['prompt_tokens'] += int(item.get('prompt_tokens') or 0)
            bucket['completion_tokens'] += int(item.get('completion_tokens') or 0)
            _update_window(bucket, item.get('started_at'), item.get('finished_at') or item.get('started_at'))

        for item in blocked:
            task_id = item.get('task_id')
            if not task_id:
                continue
            bucket = _bucket(task_id)
            bucket['blocked_count'] += 1
            _update_window(bucket, item.get('time'), item.get('time'))

        for bucket in grouped.values():
            bucket['api_cost_usd'] = round(bucket['api_cost_usd'], 8)
            if bucket['started_at'] is not None and bucket['finished_at'] is not None:
                bucket['wall_clock_seconds'] = round(max(0.0, bucket['finished_at'] - bucket['started_at']), 6)

        return grouped

    def flush_sml_manifests(
        self,
        results_dir: str | Path,
        *,
        gpu_hours: float = 0.0,
        gpu_hourly_rate_usd: float = 0.0,
    ) -> dict[str, str]:
        base = Path(results_dir)
        written: dict[str, str] = {}
        compute_cost_usd = round(float(gpu_hours) * float(gpu_hourly_rate_usd), 8)
        for task_id, stats in self.task_summaries().items():
            api_cost_usd = round(float(stats['api_cost_usd']), 8)
            total_cost_usd = round(compute_cost_usd + api_cost_usd, 8)
            manifest = {
                'wall_clock_seconds': stats['wall_clock_seconds'],
                'gpu_hours': float(gpu_hours),
                'hourly_rate_usd': float(gpu_hourly_rate_usd),
                'HourlyRateUSD': float(gpu_hourly_rate_usd),
                'compute_cost_usd': compute_cost_usd,
                'api_cost_usd': api_cost_usd,
                'total_cost_usd': total_cost_usd,
                'prompt_tokens': int(stats['prompt_tokens']),
                'completion_tokens': int(stats['completion_tokens']),
                'request_count': int(stats['request_count']),
                'cost_accounting_status': 'estimated',
            }
            out_dir = base / task_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / 'cost.json'
            tmp_path = out_dir / f'.cost.{os.getpid()}.{threading.get_ident()}.tmp'
            tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            os.replace(tmp_path, out_path)
            written[task_id] = str(out_path)
        return written


class _OpenRouterProxyHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _read_body(self):
        te = (self.headers.get('Transfer-Encoding') or '').lower()
        if 'chunked' in te:
            parts = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size = int(line.split(b';', 1)[0].strip(), 16)
                if size == 0:
                    self.rfile.readline()
                    break
                parts.append(self.rfile.read(size))
                self.rfile.read(2)
            return b''.join(parts)
        length = int(self.headers.get('Content-Length') or '0')
        return self.rfile.read(length) if length > 0 else b''

    def _target_url(self):
        rel = self.path
        if self.server.upstream_url.endswith('/api/v1') and rel.startswith('/api/v1'):
            rel = rel[len('/api/v1'):] or '/'
        return self.server.upstream_url + ('/' if not rel.startswith('/') else '') + rel

    def _capture_auth(self):
        auth = self.headers.get('Authorization') or ''
        if auth.lower().startswith('bearer '):
            token = auth[7:].strip()
            if token:
                with self.server._lock:
                    self.server._auth_bearer = token
                return
        # Anthropic SDK / Claude Code authenticate with ``x-api-key``.
        api_key = (self.headers.get('x-api-key') or '').strip()
        if api_key:
            with self.server._lock:
                self.server._auth_bearer = api_key

    def _forward(self, method):
        self._capture_auth()
        raw_task_id = self.headers.get('X-Harness-Task-Id')
        task_id = raw_task_id.strip() if isinstance(raw_task_id, str) and raw_task_id.strip() else None
        raw_sml_req_id = self.headers.get('X-SML-Request-Id')
        sml_request_id = raw_sml_req_id.strip() if isinstance(raw_sml_req_id, str) and raw_sml_req_id.strip() else None
        if task_id is None:
            raw_sml_task_id = self.headers.get('X-SML-Task-Id')
            task_id = raw_sml_task_id.strip() if isinstance(raw_sml_task_id, str) and raw_sml_task_id.strip() else None
        if task_id is None and sml_request_id is not None and '-step-' in sml_request_id:
            task_id = sml_request_id.split('-step-', 1)[0].strip() or None
        body = self._read_body() if method == 'POST' else None
        if method == 'POST' and is_anthropic_count_tokens_path(self.path):
            try:
                count_obj = json.loads(body) if body else {}
            except (UnicodeDecodeError, ValueError):
                count_obj = {}
            tok = estimate_anthropic_input_tokens(
                count_obj if isinstance(count_obj, dict) else {})
            count_payload = json.dumps({'input_tokens': tok}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(count_payload)))
            self.send_header('Connection', 'close')
            self.end_headers()
            try:
                self.wfile.write(count_payload)
                self.wfile.flush()
            except OSError:
                pass
            return
        entry = None
        is_anthropic = False
        anthropic_req_model = ''
        req_model_key = ''
        def_model_key = _canonical_model_key(self.server.default_model)
        routed_model = self.server.default_model or ''
        if method == 'POST':
            try:
                reason = self.server.gate()
            except GuardError as exc:
                reason = str(exc)
            # A gate is expected to return a non-empty string reason (or a
            # falsy value). Treat any non-string return value as "not blocked"
            # so a permissive/mock gate cannot spuriously emit a 429 guard stop.
            if isinstance(reason, str) and reason:
                with self.server._lock:
                    blocked_item = {'time': time.time(), 'reason': reason, 'path': self.path}
                    if task_id is not None:
                        blocked_item['task_id'] = task_id
                    self.server._blocked.append(blocked_item)
                    if self.server._blocked_reason is None:
                        self.server._blocked_reason = reason
                self.server.stop_event.set()
                payload = json.dumps({'error': {'message': f'opencode_guard pre-dispatch stop: {reason}',
                                                'type': 'guard_stop', 'code': 429}}).encode('utf-8')
                self.send_response(429)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Connection', 'close')
                self.end_headers()
                try:
                    self.wfile.write(payload)
                    self.wfile.flush()
                except OSError:
                    pass
                return
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, ValueError):
                payload = None
            is_anthropic = (method == 'POST'
                            and is_anthropic_messages_path(self.path))
            if is_anthropic and isinstance(payload, dict):
                anthropic_req_model = str(payload.get('model')
                                          or self.server.default_model or '')
                payload = anthropic_to_openai_request(payload)
                # Route the translated body at the chat-completions endpoint so
                # downstream routing, provider pinning and `_target_url` agree.
                self.path = ('/api/v1/chat/completions'
                             if self.path.startswith('/api/v1')
                             else '/v1/chat/completions')
            endpoint_kind = _endpoint_kind_for(self.path)
            early_raw_model = (payload.get('model')
                               if isinstance(payload, dict) and isinstance(payload.get('model'), str)
                               and payload.get('model') else self.server.default_model)
            early_model_key = _canonical_model_key(early_raw_model)
            if isinstance(payload, dict):
                # Strip provider ``$``-prefixed metadata keys from the outgoing
                # payload (including JSON ``tool_calls[].function.arguments``).
                strip_provider_dollar_keys(payload)
                # H-1: strip conflicting bundled patch tools BEFORE serializing,
                # so the forwarded ``body`` actually reflects the removal.
                _strip_conflicting_builtin_patch_tools(payload)
                # H-99: remember the tools prefix so a later compaction/summary
                # request can restore it without losing the provider tools spec.
                if (endpoint_kind in ('chat', 'responses') and early_model_key
                        and isinstance(payload.get('tools'), list) and payload['tools']):
                    with self.server._lock:
                        self.server._session_tools_prefix[(endpoint_kind, early_model_key)] = \
                            json.loads(json.dumps(payload['tools']))
                body = json.dumps(payload).encode('utf-8')
            is_compaction = (isinstance(payload, dict)
                             and _is_compaction_summary_request(payload, self.path, self.headers))
            cached_compaction_tools = None
            if is_compaction and endpoint_kind and early_model_key:
                with self.server._lock:
                    cached_compaction_tools = self.server._session_tools_prefix.get(
                        (endpoint_kind, early_model_key))
            effective_archive_dir = (getattr(self.server, 'observation_archive_dir', None)
                                     if self.server.enforce_egress_guard else None)
            if self.server.enforce_egress_guard:
                # H-6: fail closed. Malformed/non-object JSON must never pass
                # through when the egress guard is active.
                if not isinstance(payload, dict):
                    violations = ['payload_not_json_object' if body else 'empty_request_body']
                    blocked_item = {'time': time.time(), 'reason': 'egress_guard_blocked',
                                    'path': self.path, 'violations': violations}
                    if task_id is not None:
                        blocked_item['task_id'] = task_id
                    with self.server._lock:
                        self.server._blocked.append(blocked_item)
                        if self.server._blocked_reason is None:
                            self.server._blocked_reason = 'egress_guard_blocked'
                    err_payload = json.dumps({'error': {'message': f"egress_guard_blocked: {'; '.join(violations)}",
                                                        'type': 'egress_guard_blocked', 'code': 400,
                                                        'violations': violations}}).encode('utf-8')
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(err_payload)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        self.wfile.write(err_payload)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                # H-81(b) / H-99: evaluate secret/PHI/model/key policy on the
                # UNCOMPACTED payload before archiving or compacting anything, so
                # a genuine violation is rejected and never written to disk.
                def _serialized_size() -> int:
                    try:
                        return len(json.dumps(payload, separators=(',', ':')).encode('utf-8'))
                    except (TypeError, ValueError):
                        return 0

                # A compaction request may have dropped its tools; use the cached
                # tools prefix for static-worker / scoped-PHI classification.
                egress_view = ({**payload, 'tools': cached_compaction_tools}
                               if (is_compaction and cached_compaction_tools) else payload)
                is_static_worker = (not self.server.enforce_readonly_sql
                                    and bool(self.server.allowed_files)
                                    and _payload_is_static_file_worker_only(egress_view))
                if self.server.enforce_readonly_sql:
                    # SQL/runtime access can surface live data: no scoped PHI
                    # canaries are allowed through.
                    allowed_phi = frozenset()
                elif is_static_worker:
                    allowed_phi = (set(self.server.baseline_phi_tokens)
                                   | set(collect_baseline_phi_tokens(self.server.allowed_files))
                                   | set(_extract_allowed_edit_phi_tokens(
                                       egress_view, self.server.allowed_files)))
                else:
                    # Payloads without a pure static-tool set (including plain
                    # no-tool chat turns) may still echo baseline PHI already
                    # present in protected files, but nothing beyond it.
                    allowed_phi = set(self.server.baseline_phi_tokens)
                egress_violations = check_egress_payload(
                    payload,
                    allowed_models=self.server.allowed_models,
                    allowed_phi_tokens=allowed_phi,
                    max_payload_bytes=None,
                    enforce_phi_canaries=True,
                )
                if egress_violations:
                    with self.server._lock:
                        blocked_item = {'time': time.time(), 'reason': 'egress_guard_blocked',
                                        'path': self.path, 'violations': egress_violations}
                        if task_id is not None:
                            blocked_item['task_id'] = task_id
                        self.server._blocked.append(blocked_item)
                        if self.server._blocked_reason is None:
                            self.server._blocked_reason = 'egress_guard_blocked'
                    self.server.tracer.record_span('guard.egress_guard', kind='GUARDRAIL', status='ERROR',
                                                   attributes={'guardrail.name': 'egress_guard',
                                                               'guardrail.triggered': True,
                                                               'guardrail.errors': '; '.join(egress_violations)})
                    err_payload = json.dumps({'error': {'message': f"egress_guard_blocked: {'; '.join(egress_violations)}",
                                                        'type': 'egress_guard_blocked', 'code': 400,
                                                        'violations': egress_violations}}).encode('utf-8')
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(err_payload)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        self.wfile.write(err_payload)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                # Only after policy passes: archive/compact oversized payloads.
                if _serialized_size() > EGRESS_COMPACT_TRIGGER_BYTES:
                    if isinstance(payload.get('messages'), list):
                        payload['messages'], _ = strip_stale_reasoning_blocks(
                            payload['messages'], keep_recent_assistants=1
                        )
                        payload['messages'], _ = compact_stale_reads(
                            payload['messages'],
                            turn_index=len(payload['messages']),
                            keep_recent_turns=1,
                            min_total_saved_chars=256,
                            protected_files=self.server.allowed_files,
                        )
                    enforce_context_budget(payload, max_tokens=16_000,
                                           protected_files=self.server.allowed_files,
                                           archive_dir=effective_archive_dir)
                    if _serialized_size() > EGRESS_COMPACT_TRIGGER_BYTES:
                        enforce_context_budget(payload, max_tokens=8_000,
                                               protected_files=self.server.allowed_files,
                                               archive_dir=effective_archive_dir)
                    body = json.dumps(payload).encode('utf-8')
                sz = _serialized_size()
                if sz > MAX_EGRESS_PAYLOAD_BYTES:
                    egress_violations = [
                        f'payload size {sz} bytes exceeds max_payload_bytes {MAX_EGRESS_PAYLOAD_BYTES}']
                    with self.server._lock:
                        blocked_item = {'time': time.time(), 'reason': 'egress_guard_blocked',
                                        'path': self.path, 'violations': egress_violations}
                        if task_id is not None:
                            blocked_item['task_id'] = task_id
                        self.server._blocked.append(blocked_item)
                        if self.server._blocked_reason is None:
                            self.server._blocked_reason = 'egress_guard_blocked'
                    self.server.tracer.record_span('guard.egress_guard', kind='GUARDRAIL', status='ERROR',
                                                   attributes={'guardrail.name': 'egress_guard',
                                                               'guardrail.triggered': True,
                                                               'guardrail.errors': '; '.join(egress_violations)})
                    err_payload = json.dumps({'error': {'message': f"egress_guard_blocked: {'; '.join(egress_violations)}",
                                                        'type': 'egress_guard_blocked', 'code': 400,
                                                        'violations': egress_violations}}).encode('utf-8')
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(err_payload)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        self.wfile.write(err_payload)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
            with self.server._lock:
                entry = {'seq': len(self.server._dispatched) + 1, 'started_at': time.time(),
                         'finished_at': None,
                         'http_status': None, 'generation_id': None, 'stream_cost': None,
                         'prompt_tokens': 0, 'completion_tokens': 0,
                         'completed': False, 'error': None}
                if task_id is not None:
                    entry['task_id'] = task_id
                if sml_request_id is not None:
                    entry['sml_request_id'] = sml_request_id
                self.server._dispatched.append(entry)
            raw_max_steps = self.headers.get('X-Harness-Max-Steps')
            try:
                effective_max_steps = int(raw_max_steps) if raw_max_steps else self.server.max_steps
            except (TypeError, ValueError):
                effective_max_steps = self.server.max_steps
            if endpoint_kind is not None:
                with self.server._lock:
                    if not is_compaction:
                        self.server._turn_count += 1
                    turn_index = max(1, self.server._turn_count)
            else:
                turn_index = 1
            messages = payload.get('messages') if isinstance(payload, dict) else None
            notices = []
            if self.server.enforce_readonly_sql and isinstance(messages, list):
                with self.server._lock:
                    scratch = set(self.server._rejected_fanout_sql_hashes)
                # H-2: the guard compares and records ``sql_equivalence_key``
                # digests, so work on an isolated copy under the lock and merge
                # only the newly-rejected digests back into shared state.
                if sql_errors := check_readonly_sql_tool_calls(
                    messages,
                    known_tables=self.server.known_tables,
                    require_prior_inspect=self.server.require_prior_inspect,
                    unique_keys=self.server.sql_unique_keys,
                    previously_rejected_sql_hashes=scratch,
                ):
                    with self.server._lock:
                        self.server._rejected_fanout_sql_hashes |= scratch
                    notices.append(' '.join(f'[SQL GUARD ERROR: {err} — use read-only SELECT queries only]'
                                            for err in sql_errors))
                    self.server.tracer.record_span('guard.readonly_sql', kind='GUARDRAIL', status='ERROR',
                                                   attributes={'guardrail.name': 'readonly_sql',
                                                               'guardrail.triggered': True,
                                                               'guardrail.errors': '; '.join(sql_errors),
                                                               'harness.turn_index': turn_index})
            effective_reasoning_max_tokens = self.server.reasoning_max_tokens
            if not is_compaction:
                if turn_index >= 2:
                    syntax_errors = (check_allowed_files_syntax(self.server.allowed_files,
                                                                baseline_symbols=self.server.baseline_symbols)
                                     if self.server.allowed_files else [])
                    if syntax_errors:
                        notices.append(' '.join(f'[AST PREFLIGHT ERROR: {err} — fix before finishing]'
                                                for err in syntax_errors))
                        self.server.tracer.record_span('guard.ast_preflight', kind='GUARDRAIL', status='ERROR',
                                                       attributes={'guardrail.name': 'ast_preflight',
                                                                   'guardrail.triggered': True,
                                                                   'guardrail.errors': '; '.join(syntax_errors),
                                                                   'harness.turn_index': turn_index})
                    if isinstance(messages, list) and (loop_warnings := detect_duplicate_tool_calls(messages)):
                        notices.append(' '.join(f'[GUARD LOOP WARNING: {w} — change target lines/arguments or finish]'
                                                for w in loop_warnings))
                        self.server.tracer.record_span('guard.duplicate_tool_loop', kind='GUARDRAIL', status='ERROR',
                                                       attributes={'guardrail.name': 'duplicate_tool_loop',
                                                                   'guardrail.triggered': True,
                                                                   'guardrail.warnings': '; '.join(loop_warnings),
                                                                   'harness.turn_index': turn_index})
                    if isinstance(messages, list):
                        cot_warnings = check_cot_and_slop_integrity(messages)
                        if cot_warnings:
                            notices.append(' '.join(cot_warnings))
                            with self.server._lock:
                                self.server._cot_slop_warnings += len(cot_warnings)
                            self.server.tracer.record_span('guard.cot_slop_integrity', kind='GUARDRAIL', status='ERROR',
                                                           attributes={'guardrail.name': 'cot_slop_integrity',
                                                                       'guardrail.type': 'cot_slop_integrity',
                                                                       'guardrail.triggered': True,
                                                                       'guardrail.warnings': '; '.join(cot_warnings),
                                                                       'harness.turn_index': turn_index})
                # H-32: edit-oscillation / untested-edit plateau guard.
                if isinstance(messages, list):
                    osc = detect_edit_oscillation(messages,
                                                  has_exec_tool=_payload_has_exec_tool(payload))
                    if osc:
                        notices.append(
                            f"[HARNESS PLATEAU GUARD: you are oscillating on {osc['file']} "
                            f"({osc['reason']}) — re-read the target section once to verify exact "
                            f"file contents, rethink the root cause, and never claim edits are "
                            f"applied unless verified on disk]")
                        self.server.tracer.record_span('guard.edit_oscillation', kind='GUARDRAIL', status='ERROR',
                                                       attributes={'guardrail.name': 'edit_oscillation',
                                                                   'guardrail.triggered': True,
                                                                   'guardrail.file': osc['file'],
                                                                   'guardrail.reason': osc['reason'],
                                                                   'harness.turn_index': turn_index})
                # H-87: zero-edit read-stall force-edit deadline nudge.
                if turn_index >= 3 and isinstance(messages, list):
                    if stall := detect_zero_edit_read_stall(messages, min_read_turns=3):
                        notices.append(
                            f"[HARNESS FORCE-EDIT DEADLINE: {stall['read_calls']} reads completed "
                            f"with 0 edits. Stop reading and apply your best edit NOW.]")
                        self.server.tracer.record_span('guard.zero_edit_stall_nudge', kind='GUARDRAIL',
                                                       attributes={'guardrail.name': 'zero_edit_stall_nudge',
                                                                   'guardrail.triggered': True,
                                                                   'harness.read_calls': stall['read_calls'],
                                                                   'harness.turn_index': turn_index})
                        effective_reasoning_max_tokens = min(
                            int(self.server.reasoning_max_tokens or 1024), 1024)
                # Last step / hard read-stall: drop read-only exploration tools so
                # the model can only mutate or submit.
                hard_stall = (detect_zero_edit_read_stall(messages, min_read_turns=5)
                              if isinstance(messages, list) else None)
                narrow_tools = False
                if effective_max_steps is not None and turn_index >= max(1, effective_max_steps):
                    narrow_tools = True
                elif hard_stall is not None:
                    narrow_tools = True
                if narrow_tools and isinstance(payload, dict):
                    removed_tools = _narrow_tools_to_mutations_only(payload)
                    if removed_tools:
                        notices.append('[HARNESS TOOL NARROWING: last step / read stall — read-only tools %s removed; finish with an edit or submit]'
                                       % ', '.join(removed_tools))
                        self.server.tracer.record_span(
                            'guard.last_turn_tool_narrowing', kind='GUARDRAIL', status='OK',
                            attributes={'guardrail.name': 'last_turn_tool_narrowing',
                                        'guardrail.removed_tools': ', '.join(removed_tools),
                                        'harness.turn_index': turn_index})
                        body = json.dumps(payload).encode('utf-8')
                if notices and messages:
                    last = messages[-1]
                    if isinstance(last, dict):
                        notice = '\n' + '\n'.join(notices)
                        content = last.get('content')
                        if isinstance(content, list):
                            content.append({'type': 'text', 'text': notice})
                        else:
                            last['content'] = (content if isinstance(content, str) else '') + notice
                        body = json.dumps(payload).encode('utf-8')
                # H-17: inject recovery hints on trailing edit-target mismatch results.
                if isinstance(payload, dict) and isinstance(payload.get('messages'), list):
                    new_msgs, hints_injected = inject_edit_failure_hints(payload['messages'])
                    if hints_injected > 0:
                        payload['messages'] = new_msgs
                        with self.server._lock:
                            self.server._edit_hints_injected += hints_injected
                        body = json.dumps(payload).encode('utf-8')
                        self.server.tracer.record_span(
                            'guard.edit_failure_hint',
                            kind='GUARDRAIL',
                            attributes={
                                'guardrail.name': 'edit_failure_hint',
                                'guardrail.triggered': True,
                                'harness.edit_hints_injected': hints_injected,
                                'harness.turn_index': turn_index,
                            },
                        )
                # H-21: inject read-guard hints (permission denied / read budget).
                if isinstance(payload, dict) and isinstance(payload.get('messages'), list):
                    new_msgs, read_hints = inject_read_guard_hints(payload['messages'])
                    if read_hints > 0:
                        payload['messages'] = new_msgs
                        body = json.dumps(payload).encode('utf-8')
                        self.server.tracer.record_span(
                            'guard.read_guard_hint',
                            kind='GUARDRAIL',
                            attributes={
                                'guardrail.name': 'read_guard_hint',
                                'guardrail.triggered': True,
                                'harness.read_hints_injected': read_hints,
                                'harness.turn_index': turn_index,
                            },
                        )
                # H-30: only on epoch turns (turn_index >= 6, every 3rd turn) and
                # only when the rewrite saves enough characters to justify busting
                # the upstream KV-cache prefix; minor re-reads stay untouched so
                # cached prefixes remain valid on intermediate turns.
                if (
                    turn_index >= 6
                    and turn_index % 3 == 0
                    and isinstance(payload, dict)
                    and isinstance(payload.get('messages'), list)
                ):
                    new_msgs, compacted = compact_stale_reads(
                        payload['messages'], turn_index=turn_index, min_total_saved_chars=2400,
                        protected_files=self.server.allowed_files,
                        remaining_turns=(max(0, effective_max_steps - turn_index)
                                         if effective_max_steps is not None else None),
                        cache_write_read_ratio=(1.0 if self.server.upstream_mode in ('vllm', 'llamacpp')
                                                else DEFAULT_KV_CACHE_WRITE_READ_RATIO),
                    )
                    if compacted > 0:
                        payload['messages'] = new_msgs
                        with self.server._lock:
                            self.server._compacted_reads += compacted
                        body = json.dumps(payload).encode('utf-8')
                        self.server.tracer.record_span('guard.stale_read_compaction', kind='GUARDRAIL',
                                                       attributes={'guardrail.name': 'stale_read_compaction',
                                                                   'guardrail.triggered': True,
                                                                   'harness.compacted_count': compacted,
                                                                   'harness.turn_index': turn_index})
            if is_compaction and cached_compaction_tools:
                payload['tools'] = json.loads(json.dumps(cached_compaction_tools))
                payload['tool_choice'] = 'none'
                body = json.dumps(payload).encode('utf-8')
            # H-31: SWE-Pruner Lite — compact bloated test/traceback tool
            # outputs before the context-budget compaction runs, so oversized
            # pytest dumps never reach the upstream prompt.
            if isinstance(payload, dict) and isinstance(payload.get('messages'), list):
                pruned_msgs, pruned_count = prune_noisy_tool_outputs(
                    payload['messages'], archive_dir=effective_archive_dir)
                if pruned_count > 0:
                    payload['messages'] = pruned_msgs
                    body = json.dumps(payload).encode('utf-8')
                    self.server.tracer.record_span(
                        'guard.swe_pruner',
                        kind='GUARDRAIL',
                        attributes={
                            'guardrail.name': 'swe_pruner',
                            'guardrail.triggered': True,
                            'harness.pruned_tool_outputs': pruned_count,
                            'harness.turn_index': turn_index,
                        },
                    )
            if (
                self.server.max_context_tokens is not None
                and isinstance(payload, dict)
                and isinstance(payload.get('messages'), list)
            ):
                new_msgs, stats = compact_context_window(
                    payload['messages'], max_context_tokens=self.server.max_context_tokens,
                    protected_files=self.server.allowed_files,
                    archive_dir=effective_archive_dir,
                )
                if stats['truncated_messages'] > 0:
                    payload['messages'] = new_msgs
                    with self.server._lock:
                        self.server._compacted_reads += stats['truncated_messages']
                    body = json.dumps(payload).encode('utf-8')
                    self.server.tracer.record_span(
                        'guard.context_budget',
                        kind='GUARDRAIL',
                        attributes={
                            'guardrail.name': 'context_budget',
                            'guardrail.triggered': True,
                            'harness.truncated_messages': stats['truncated_messages'],
                            'harness.tokens_before': stats['tokens_before'],
                            'harness.tokens_after': stats['tokens_after'],
                            'harness.max_context_tokens': self.server.max_context_tokens,
                        },
                    )
            # Provider routing runs last so notices injected above land inside the
            # payload that apply_provider_routing scans for error signals, letting
            # the same turn immediately use the error-recovery reasoning budget.
            req_raw_model = (payload.get('model')
                             if isinstance(payload, dict) and isinstance(payload.get('model'), str)
                             and payload.get('model') else self.server.default_model)
            req_model_key = _canonical_model_key(req_raw_model)
            with self.server._lock:
                degraded_snapshot = set(self.server.degraded_providers)
                if req_model_key and def_model_key and req_model_key != def_model_key:
                    sticky_snapshot = self.server._sticky_by_model.get(req_model_key)
                else:
                    sticky_snapshot = self.server.sticky_provider
            if (req_model_key and def_model_key and req_model_key != def_model_key
                    and sticky_snapshot is None and self.server.health_store is not None):
                sticky_snapshot = self.server.health_store.get_sticky(req_raw_model)
            body = apply_provider_routing(body, self.path, default_model=self.server.default_model,
                                          turn_index=turn_index,
                                          reasoning_max_tokens=effective_reasoning_max_tokens,
                                          degraded_providers=degraded_snapshot,
                                          sticky_provider=sticky_snapshot,
                                          upstream_mode=self.server.upstream_mode,
                                          fallback_teacher_model=self.server.fallback_teacher_model,
                                          allow_escalation=not is_compaction)
            front_provider = None
            routed_model = self.server.default_model or ''
            applied_reasoning_max_tokens = None
            try:
                routed_payload = json.loads(body)
                if isinstance(routed_payload, dict):
                    provider = routed_payload.get('provider')
                    if isinstance(provider, dict) and isinstance(provider.get('order'), list) and provider['order']:
                        front_provider = provider['order'][0]
                    if isinstance(routed_payload.get('model'), str) and routed_payload['model']:
                        routed_model = routed_payload['model']
                    reasoning = routed_payload.get('reasoning')
                    if isinstance(reasoning, dict) and isinstance(reasoning.get('max_tokens'), (int, float)):
                        applied_reasoning_max_tokens = reasoning['max_tokens']
            except (UnicodeDecodeError, ValueError):
                pass
        headers = {'Accept-Encoding': 'identity', 'Connection': 'close'}
        for h in ('Authorization', 'Content-Type', 'Accept', 'HTTP-Referer', 'X-Title', 'User-Agent'):
            val = self.headers.get(h)
            if val is not None:
                headers[h] = val
        if 'Authorization' not in headers:
            api_key = (self.headers.get('x-api-key') or '').strip()
            if api_key:
                headers['Authorization'] = f'Bearer {api_key}'
        req = urllib.request.Request(self._target_url(), data=body, headers=headers, method=method)
        req_start = time.monotonic()
        degraded_provider = [front_provider]

        def _mark_degraded(name):
            if not name:
                return
            from .routing import canonicalize_provider_slug
            canon = canonicalize_provider_slug(name) or name
            with self.server._lock:
                self.server.degraded_providers.add(canon)
                if (self.server.sticky_provider in (name, canon)
                        or canonicalize_provider_slug(self.server.sticky_provider or '') == canon):
                    self.server.sticky_provider = None
                for stale_key in [k for k, v in self.server._sticky_by_model.items()
                                  if canonicalize_provider_slug(v or '') == canon]:
                    self.server._sticky_by_model.pop(stale_key, None)
            if self.server.health_store is not None:
                self.server.health_store.mark_degraded(name)
            self.server.tracer.record_span('guard.provider_circuit_breaker', kind='GUARDRAIL', status='ERROR',
                                           attributes={'guardrail.name': 'provider_circuit_breaker',
                                                       'guardrail.triggered': True,
                                                       'llm.provider': name})

        def _provider_from_body(raw):
            if not raw:
                return None
            try:
                err_payload = json.loads(raw)
            except (UnicodeDecodeError, ValueError):
                return None
            if isinstance(err_payload, dict):
                for key in ('provider', 'provider_name'):
                    val = err_payload.get(key)
                    if isinstance(val, str) and val:
                        return val
                    if isinstance(val, dict) and isinstance(val.get('name'), str):
                        return val['name']
            return None

        req_start_ns = time.time_ns()
        resp = None
        headers_sent = False
        status = None
        ctype = None
        is_sse = False
        preflight_chunks: list[bytes] = []
        first_byte_elapsed = 0.0
        stream_start = 0.0
        streamed_delta_chars = 0
        sse_delta_chunks = 0
        try:
            for attempt in range(2):
                try:
                    attempt_start = time.monotonic()
                    resp = urllib.request.urlopen(req, timeout=self.server.request_timeout)
                    status = getattr(resp, 'status', 200)
                    hdr_provider = resp.headers.get('X-OpenRouter-Provider')
                    if hdr_provider:
                        degraded_provider[0] = hdr_provider
                    ctype = resp.headers.get('Content-Type')
                    is_sse = bool(ctype and 'event-stream' in ctype.lower())
                    # Preflight: for SSE streams, buffer leading keepalive/blank
                    # comment lines so a keepalive-only stall (upstream never
                    # sends the first real token) raises TimeoutError BEFORE we
                    # commit a response to the client -- letting the retry loop
                    # below fail over to the next provider instead of hanging
                    # until worker_timeout.
                    preflight_chunks = []
                    if is_sse:
                        # TTFT budget: a keepalive-only stall must fail over
                        # within the TTFT timeout, not the full request
                        # timeout; Phase B gets a looser inter-chunk stall
                        # timeout (never below 30s).
                        ttft_budget = min(float(self.server.request_timeout),
                                          float(_effective_ttft_timeout()))
                        stream_start = time.monotonic()
                        sock = getattr(getattr(getattr(resp, 'fp', None), 'raw', None),
                                       '_sock', None)
                        try:
                            sock.settimeout(ttft_budget)
                        except Exception:
                            pass
                        try:
                            while True:
                                remaining = ttft_budget - (
                                    time.monotonic() - stream_start)
                                if remaining <= 0:
                                    raise TimeoutError('sse_first_token_timeout')
                                try:
                                    sock.settimeout(max(0.05, remaining))
                                except Exception:
                                    pass
                                first_chunk = resp.readline()
                                if not first_chunk:
                                    break
                                if (first_chunk.strip() == b''
                                        or first_chunk.lstrip().startswith(b':')):
                                    preflight_chunks.append(first_chunk)
                                    if (time.monotonic() - stream_start
                                            > ttft_budget):
                                        raise TimeoutError('sse_first_token_timeout')
                                    continue
                                preflight_chunks.append(first_chunk)
                                # SSE preflight provider-error detection: an
                                # in-stream error JSON as the first data line
                                # must fail over BEFORE headers are committed.
                                if first_chunk.lstrip().startswith(b'data:'):
                                    raw_data = first_chunk.lstrip()[5:].strip()
                                    if raw_data and raw_data != b'[DONE]':
                                        try:
                                            err_obj = json.loads(raw_data)
                                        except (UnicodeDecodeError, ValueError):
                                            err_obj = None
                                        if isinstance(err_obj, dict):
                                            ch0 = None
                                            if isinstance(err_obj.get('choices'), list) \
                                                    and err_obj['choices']:
                                                ch0 = err_obj['choices'][0]
                                            err_hit = bool(err_obj.get('error'))
                                            if not err_hit and isinstance(ch0, dict):
                                                delta = (ch0.get('delta')
                                                         if isinstance(ch0.get('delta'), dict)
                                                         else {})
                                                err_hit = (
                                                    bool(ch0.get('error'))
                                                    or (ch0.get('finish_reason') == 'error'
                                                        and not delta.get('content')
                                                        and not delta.get('tool_calls')))
                                            if err_hit:
                                                prov = (err_obj.get('provider')
                                                        or err_obj.get('provider_name'))
                                                if isinstance(prov, str) and prov:
                                                    degraded_provider[0] = prov
                                                raise TimeoutError(
                                                    'sse_preflight_provider_error')
                                break
                        finally:
                            try:
                                # Phase B inter-chunk stall timeout: looser
                                # than the TTFT budget but still bounded, so
                                # a mid-stream keepalive stall cannot hang
                                # until worker_timeout.
                                sock.settimeout(min(
                                    float(self.server.request_timeout),
                                    max(float(_effective_ttft_timeout()), 30.0)))
                            except Exception:
                                pass
                    first_byte_elapsed = time.monotonic() - attempt_start
                    break
                except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
                    try:
                        if resp is not None:
                            resp.close()
                    except Exception:
                        pass
                    if (isinstance(exc, urllib.error.URLError)
                            and not isinstance(exc.reason, (TimeoutError, socket.timeout))):
                        raise
                    if attempt == 0:
                        failed_provider = degraded_provider[0] or self.server.sticky_provider
                        if (failed_provider
                                or (body and (self.server.sticky_provider
                                              or routed_model in MODEL_PROVIDER_PREFS))):
                            _mark_degraded(failed_provider)
                            if body:
                                with self.server._lock:
                                    degraded_snapshot = set(self.server.degraded_providers)
                                    sticky_snapshot = None
                                retry_body = apply_provider_routing(
                                    body, self.path,
                                    default_model=self.server.default_model,
                                    turn_index=turn_index,
                                    reasoning_max_tokens=effective_reasoning_max_tokens,
                                    degraded_providers=degraded_snapshot,
                                    sticky_provider=None,
                                    upstream_mode=self.server.upstream_mode,
                                    fallback_teacher_model=self.server.fallback_teacher_model,
                                    allow_escalation=not is_compaction)
                                next_provider = None
                                ignored_slugs = set()
                                try:
                                    retry_payload = json.loads(retry_body)
                                    if isinstance(retry_payload, dict):
                                        provider = retry_payload.get('provider')
                                        if isinstance(provider, dict):
                                            if isinstance(provider.get('order'), list) and provider['order']:
                                                next_provider = provider['order'][0]
                                            if isinstance(provider.get('ignore'), list):
                                                ignored_slugs = {
                                                    canonicalize_provider_slug(x)
                                                    for x in provider['ignore']
                                                    if isinstance(x, str)
                                                }
                                except (UnicodeDecodeError, ValueError):
                                    pass
                                allowed_retry = (
                                    (next_provider
                                     and canonicalize_provider_slug(next_provider) not in {canonicalize_provider_slug(p) for p in degraded_snapshot}
                                     and canonicalize_provider_slug(next_provider) != canonicalize_provider_slug(failed_provider or ''))
                                    or (next_provider is None
                                        and failed_provider
                                        and canonicalize_provider_slug(failed_provider) in ignored_slugs)
                                )
                                if allowed_retry:
                                    body = retry_body
                                    degraded_provider[0] = next_provider
                                    req = urllib.request.Request(self._target_url(), data=body,
                                                                 headers=headers, method=method)
                                    continue
                    raise
            def _record_healthy_sticky(raw_obs):
                if not raw_obs:
                    return
                observed = canonicalize_provider_slug(raw_obs) or raw_obs
                target_key = _canonical_model_key(routed_model or self.server.default_model)
                newly_pinned = False
                with self.server._lock:
                    if observed not in self.server.degraded_providers:
                        if target_key and self.server._sticky_by_model.get(target_key) is None:
                            self.server._sticky_by_model[target_key] = observed
                            newly_pinned = True
                        if ((not def_model_key or not req_model_key or req_model_key == def_model_key)
                                and self.server.sticky_provider is None):
                            self.server.sticky_provider = observed
                            newly_pinned = True
                if newly_pinned and self.server.health_store is not None:
                    store_model = ((routed_model or self.server.default_model)
                                   if self.server.default_model is not None else None)
                    self.server.health_store.set_sticky(observed, store_model)
            sse_adapter = (AnthropicSSEStreamAdapter(requested_model=anthropic_req_model)
                           if is_anthropic else None)
            with resp:
                if entry is not None:
                    with self.server._lock:
                        entry['http_status'] = status
                self.send_response(status)
                if ctype:
                    self.send_header('Content-Type', ctype)
                if is_sse:
                    self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                # 200 SSE headers are now on the wire; a later OSError
                # (client disconnect / keepalive stall) must NOT try to
                # emit an HTTP 502 after the response already started.
                headers_sent = True
                tail = b''
                non_sse_chunks = [] if (entry is not None and not is_sse) else None
                non_sse_bytes = 0

                def _write_out(data):
                    """Write client bytes, translating upstream SSE for Anthropic."""
                    if sse_adapter is not None:
                        data = sse_adapter.feed_line(data)
                    if not data:
                        return
                    self.wfile.write(data)
                    self.wfile.flush()

                err_frame = (
                    b'data: {"error":{"message":"sse_stream_wall_timeout","code":504}}\n'
                    if sse_adapter is not None else
                    b'\n\ndata: {"error":{"message":"sse_stream_wall_timeout","code":504}}\n\n')

                def _accumulate_sse_delta(obj):
                    """Estimate streamed generation size from SSE deltas.

                    Used when the upstream never sends a usage block: sum
                    visible string fields across delta shapes for both the
                    chat/completions and responses endpoints.
                    """
                    nonlocal streamed_delta_chars, sse_delta_chunks
                    if not isinstance(obj, dict):
                        return
                    added = 0
                    responses_delta = obj.get('delta')
                    if isinstance(responses_delta, str):
                        added += len(responses_delta)
                    choices = obj.get('choices')
                    if isinstance(choices, list):
                        for ch in choices:
                            if not isinstance(ch, dict):
                                continue
                            delta = ch.get('delta')
                            if not isinstance(delta, dict):
                                continue
                            for field in ('content', 'reasoning', 'reasoning_content'):
                                val = delta.get(field)
                                if isinstance(val, str):
                                    added += len(val)
                            calls = delta.get('tool_calls')
                            if isinstance(calls, list):
                                for call in calls:
                                    if not isinstance(call, dict):
                                        continue
                                    fn = call.get('function')
                                    if isinstance(fn, dict):
                                        args = fn.get('arguments')
                                        if isinstance(args, str):
                                            added += len(args)
                    if added:
                        streamed_delta_chars += added
                        sse_delta_chunks += 1

                def _apply_usage_obj(obj):
                    if not isinstance(obj, dict):
                        return
                    _accumulate_sse_delta(obj)
                    gen_id = obj.get('id')
                    prov = obj.get('provider') or obj.get('provider_name')
                    if isinstance(prov, str) and prov and not hdr_provider:
                        degraded_provider[0] = prov
                    usage = obj.get('usage')
                    with self.server._lock:
                        if isinstance(gen_id, str) and gen_id and entry['generation_id'] is None:
                            entry['generation_id'] = gen_id
                        if isinstance(usage, dict):
                            pt = usage.get('prompt_tokens')
                            if pt is None:
                                pt = usage.get('input_tokens')
                            ct = usage.get('completion_tokens')
                            if ct is None:
                                ct = usage.get('output_tokens')
                            cost = usage.get('cost')
                            if isinstance(pt, (int, float)):
                                entry['prompt_tokens'] = int(pt)
                            if isinstance(ct, (int, float)):
                                entry['completion_tokens'] = int(ct)
                            if isinstance(cost, (int, float)):
                                entry['stream_cost'] = float(cost)

                overthink_tracker = (
                    _OverthinkStreamTracker(self.server.max_think_tokens)
                    if (is_sse and self.server.max_think_tokens is not None)
                    else None
                )
                overthink_tripped = False

                def _check_overthink_chunk(raw_chunk: bytes) -> bool:
                    nonlocal overthink_tripped
                    if overthink_tracker is None or overthink_tripped:
                        return False
                    stripped_line = raw_chunk.strip()
                    if not stripped_line.startswith(b'data:'):
                        return False
                    raw_payload = stripped_line[5:].strip()
                    if not raw_payload or raw_payload == b'[DONE]':
                        return False
                    try:
                        parsed_obj = json.loads(raw_payload)
                    except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
                        return False
                    if not overthink_tracker.feed_sse_obj(parsed_obj):
                        return False
                    overthink_tripped = True
                    with self.server._lock:
                        self.server._overthink_breaks += 1
                        if entry is not None:
                            entry['overthink_tripped'] = True
                    try:
                        self.server.tracer.record_span(
                            'guard.overthink_circuit_breaker',
                            kind='GUARDRAIL',
                            status='ERROR',
                            attributes={
                                'guardrail.name': 'overthink_circuit_breaker',
                                'guardrail.triggered': True,
                                'harness.max_think_tokens': int(self.server.max_think_tokens),
                                'harness.estimated_think_tokens': overthink_tracker.estimated_tokens,
                            },
                        )
                    except Exception:
                        pass
                    try:
                        if overthink_tracker.in_inline_think:
                            _write_out(
                                b'data: {"choices":[{"index":0,"delta":{"content":"</think>\\n"},'
                                b'"finish_reason":null}]}\n\n'
                            )
                        _write_out(
                            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n'
                            b'data: [DONE]\n\n'
                        )
                    except OSError:
                        pass
                    return True

                # Feed preflight (keepalive/first real) chunks through the
                # same stream processing path.
                for pc in preflight_chunks:
                    chunk = pc
                    if entry is not None:
                        stripped = chunk.strip()
                        if stripped.startswith(b'data:'):
                            raw_json = stripped[5:].strip()
                            if raw_json and raw_json != b'[DONE]':
                                try:
                                    _apply_usage_obj(json.loads(raw_json))
                                except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
                                    pass
                    if _check_overthink_chunk(chunk):
                        break
                    _write_out(chunk)
                while not overthink_tripped:
                    # Never touch resp.fp.read1 directly:
                    # decode upstream HTTP/1.1 Transfer-Encoding: chunked frames safely.
                    if is_sse:
                        # Hard wall-clock cap: demote slow-drip/stalled streams at
                        # 95s, while granting healthy >=min_tps streams up to 240s.
                        raw_cap = float(_effective_max_stream_seconds())
                        stream_elapsed = max(0.05, time.monotonic() - stream_start)
                        live_tokens = max(streamed_delta_chars // 4, sse_delta_chunks)
                        if (raw_cap >= _DEFAULT_MAX_STREAM_SECONDS
                                and live_tokens >= 64
                                and (live_tokens / stream_elapsed) >= float(_effective_min_stream_tps())):
                            effective_stream_cap = max(raw_cap, 240.0)
                        else:
                            effective_stream_cap = raw_cap
                        remaining_stream = effective_stream_cap - (
                            time.monotonic() - stream_start)
                        if remaining_stream <= 0:
                            if entry is not None:
                                with self.server._lock:
                                    entry['error'] = 'sse_stream_wall_timeout'
                            _mark_degraded(degraded_provider[0])
                            try:
                                self.server.tracer.record_span(
                                    'guard.slow_stream_demotion', kind='GUARDRAIL',
                                    status='ERROR',
                                    attributes={'guardrail.name': 'slow_stream_demotion',
                                                'guardrail.triggered': True,
                                                'llm.provider': degraded_provider[0] or '',
                                                'harness.reason': 'sse_stream_wall_timeout'})
                            except Exception:
                                pass
                            try:
                                _write_out(err_frame)
                            except OSError:
                                pass
                            break
                        else:
                            inter_chunk_timeout = min(
                                float(self.server.request_timeout),
                                max(float(_effective_ttft_timeout()), 30.0))
                            try:
                                _sock_b = getattr(getattr(getattr(resp, 'fp', None), 'raw', None),
                                                  '_sock', None)
                                if _sock_b is not None:
                                    _sock_b.settimeout(max(0.05, min(inter_chunk_timeout, remaining_stream)))
                            except Exception:
                                pass
                            try:
                                chunk = resp.readline()
                            except (TimeoutError, socket.timeout) as exc:
                                if (time.monotonic() - stream_start) >= effective_stream_cap:
                                    if entry is not None:
                                        with self.server._lock:
                                            entry['error'] = 'sse_stream_wall_timeout'
                                    _mark_degraded(degraded_provider[0])
                                    try:
                                        self.server.tracer.record_span(
                                            'guard.slow_stream_demotion', kind='GUARDRAIL',
                                            status='ERROR',
                                            attributes={'guardrail.name': 'slow_stream_demotion',
                                                        'guardrail.triggered': True,
                                                        'llm.provider': degraded_provider[0] or '',
                                                        'harness.reason': 'sse_stream_wall_timeout'})
                                    except Exception:
                                        pass
                                    try:
                                        _write_out(err_frame)
                                    except OSError:
                                        pass
                                    break
                                raise
                    else:
                        chunk = resp.read(4096)
                    if not chunk:
                        if sse_adapter is not None:
                            tail_out = sse_adapter.finish()
                            if tail_out:
                                try:
                                    self.wfile.write(tail_out)
                                    self.wfile.flush()
                                except OSError:
                                    pass
                        if non_sse_chunks:
                            try:
                                _apply_usage_obj(json.loads(b''.join(non_sse_chunks)))
                            except (UnicodeDecodeError, ValueError):
                                pass
                        if entry is not None:
                            with self.server._lock:
                                entry['completed'] = True
                        break
                    if entry is not None:
                        if non_sse_chunks is not None and non_sse_bytes < 2_000_000:
                            non_sse_chunks.append(chunk)
                            non_sse_bytes += len(chunk)
                        if is_sse:
                            stripped = chunk.strip()
                            if stripped.startswith(b'data:'):
                                raw_json = stripped[5:].strip()
                                if raw_json and raw_json != b'[DONE]':
                                    try:
                                        _apply_usage_obj(json.loads(raw_json))
                                    except (UnicodeDecodeError, ValueError):
                                        pass
                        window = tail + chunk
                        m_id = GEN_ID_RE.search(window)
                        m_cost = STREAM_COST_RE.search(window)
                        m_pt = PROMPT_TOKENS_RE.search(window)
                        m_ct = COMPLETION_TOKENS_RE.search(window)
                        m_prov = re.search(rb'"provider(?:_name)?"\s*:\s*"([^"]+)"', window)
                        if m_prov and not hdr_provider:
                            degraded_provider[0] = m_prov.group(1).decode('utf-8', 'replace')
                        if m_id or m_cost or m_pt or m_ct:
                            with self.server._lock:
                                if m_id and entry['generation_id'] is None:
                                    entry['generation_id'] = m_id.group(1).decode('ascii')
                                if m_cost:
                                    try:
                                        entry['stream_cost'] = float(m_cost.group(1))
                                    except ValueError:
                                        pass
                                if m_pt and not entry['prompt_tokens']:
                                    try:
                                        entry['prompt_tokens'] = int(m_pt.group(1))
                                    except ValueError:
                                        pass
                                if m_ct and not entry['completion_tokens']:
                                    try:
                                        entry['completion_tokens'] = int(m_ct.group(1))
                                    except ValueError:
                                        pass
                        tail = window[-160:]
                    if is_sse and _check_overthink_chunk(chunk):
                        break
                    if is_sse or non_sse_chunks is None:
                        try:
                            _write_out(chunk)
                        except OSError:
                            if entry is not None:
                                with self.server._lock:
                                    entry['error'] = 'client_disconnected'
                            break
                if not chunk and non_sse_chunks:
                    # Buffered non-SSE JSON response: strip provider `$`-keys
                    # (e.g. `$FUNCTION_NAME` inside tool-call arguments) before
                    # writing the body to the client.
                    raw = b''.join(non_sse_chunks)
                    try:
                        obj = json.loads(raw)
                    except (UnicodeDecodeError, ValueError):
                        obj = None
                    if isinstance(obj, dict):
                        _apply_usage_obj(obj)
                        strip_provider_dollar_keys(obj)
                        if is_anthropic:
                            obj = openai_to_anthropic_response(
                                obj, requested_model=anthropic_req_model)
                        raw = json.dumps(obj).encode('utf-8')
                    try:
                        self.wfile.write(raw)
                        self.wfile.flush()
                    except OSError:
                        if entry is not None:
                            with self.server._lock:
                                entry['error'] = 'client_disconnected'
                total_stream_elapsed = time.monotonic() - attempt_start
                gen_window = max(0.1, total_stream_elapsed - first_byte_elapsed)
                effective_comp_tokens = int((entry or {}).get('completion_tokens') or 0) or max(streamed_delta_chars // 4, sse_delta_chunks)
                if first_byte_elapsed > _effective_latency_threshold():
                    _mark_degraded(degraded_provider[0])
                elif entry and entry.get('error') == 'sse_stream_wall_timeout':
                    # Already demoted at the wall timeout; never pin sticky
                    # for a stream we had to kill.
                    pass
                elif is_sse and total_stream_elapsed > _effective_stream_duration_threshold() \
                        and (effective_comp_tokens / gen_window) < _effective_min_stream_tps():
                    _mark_degraded(degraded_provider[0])
                    try:
                        self.server.tracer.record_span(
                            'guard.slow_stream_demotion', kind='GUARDRAIL',
                            status='ERROR',
                            attributes={'guardrail.name': 'slow_stream_demotion',
                                        'guardrail.triggered': True,
                                        'llm.provider': degraded_provider[0] or '',
                                        'harness.reason': 'slow_stream_throughput'})
                    except Exception:
                        pass
                elif status == 200 and degraded_provider[0] and not (entry and entry.get('error')):
                    _record_healthy_sticky(degraded_provider[0])
        except urllib.error.HTTPError as exc:
            err_body = exc.read() if exc.fp else b''
            if exc.code == 402:
                with self.server._lock:
                    blocked_item = {'time': time.time(), 'reason': 'upstream_payment_required_402', 'path': self.path}
                    if task_id is not None:
                        blocked_item['task_id'] = task_id
                    self.server._blocked.append(blocked_item)
                    if self.server._blocked_reason is None:
                        self.server._blocked_reason = 'upstream_payment_required_402'
                self.server.stop_event.set()
            if exc.code == 429 or exc.code >= 500:
                _mark_degraded(exc.headers.get('X-OpenRouter-Provider') or _provider_from_body(err_body) or degraded_provider[0])
            if entry is not None:
                m_id = GEN_ID_RE.search(err_body)
                with self.server._lock:
                    entry['http_status'] = exc.code
                    entry['error'] = f'HTTP_{exc.code}'
                    if m_id and entry['generation_id'] is None:
                        entry['generation_id'] = m_id.group(1).decode('ascii')
            try:
                self.send_response(exc.code)
                self.send_header('Content-Type', exc.headers.get('Content-Type', 'application/json'))
                self.send_header('Content-Length', str(len(err_body)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(err_body)
                self.wfile.flush()
            except OSError:
                pass
        except OSError as exc:
            _mark_degraded(degraded_provider[0])
            if entry is not None:
                with self.server._lock:
                    entry['error'] = type(exc).__name__
            if headers_sent:
                # The 200 SSE response is already committed to the client;
                # emitting an HTTP 502 error head here would only corrupt the
                # open stream. Record and terminate silently.
                pass
            else:
                try:
                    payload = json.dumps({'error': {'message': type(exc).__name__}}).encode('utf-8')
                    self.send_response(502)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(payload)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                except OSError:
                    pass
        finally:
            if entry is not None:
                with self.server._lock:
                    entry['finished_at'] = time.time()
                span_attrs = {
                    'gen_ai.system': 'openrouter',
                    'gen_ai.request.model': routed_model,
                    'llm.model_name': routed_model,
                    'llm.provider': degraded_provider[0] or front_provider or '',
                    'gen_ai.response.id': entry.get('generation_id') or '',
                    'gen_ai.usage.cost_usd': entry.get('stream_cost') or 0.0,
                    'harness.turn_index': turn_index,
                    'harness.reasoning_max_tokens': applied_reasoning_max_tokens,
                    'http.status_code': entry.get('http_status') or 0,
                }
                if task_id is not None:
                    span_attrs['harness.task_id'] = task_id
                self.server.tracer.record_span('gen_ai.chat', kind='LLM',
                                               start_time_ns=req_start_ns,
                                               end_time_ns=time.time_ns(),
                                               status='ERROR' if entry.get('error') else 'OK',
                                               attributes=span_attrs)

    def do_POST(self):
        self._forward('POST')

    def do_GET(self):
        self._forward('GET')


@contextmanager
def openrouter_proxy(gate, *, upstream_url=OPENROUTER_UPSTREAM, request_timeout=300, default_model=None,
                     reasoning_max_tokens=None, allowed_files=None,
                     health_store: ProviderHealthStore | None = None, tracer: HarnessTracer | None = None,
                     allowed_models: Iterable[str] | None = None, enforce_egress_guard: bool = False,
                     enforce_readonly_sql: bool = False, known_tables: Iterable[str] | None = None,
                     require_prior_inspect: bool = False, dbt_workspace: str | Path | None = None,
                     host: str = '127.0.0.1', port: int = 0,
                     upstream_mode: str = 'openrouter', fallback_teacher_model: str | None = None,
                     max_context_tokens: int | None = None,
                     sml_results_dir: str | Path | None = None,
                     max_steps: int | None = None,
                     max_think_tokens: int | None = None,
                     read_only_files: Iterable[str] | None = None,
                     observation_archive_dir: str | Path | None = None,
                     sql_unique_keys: Mapping[str, Collection[str]] | None = None):
    srv = OpenRouterGuardProxy(gate, upstream_url=upstream_url, request_timeout=request_timeout,
                               default_model=default_model, reasoning_max_tokens=reasoning_max_tokens,
                               allowed_files=allowed_files, health_store=health_store, tracer=tracer,
                               allowed_models=allowed_models, enforce_egress_guard=enforce_egress_guard,
                               enforce_readonly_sql=enforce_readonly_sql, known_tables=known_tables,
                               require_prior_inspect=require_prior_inspect, dbt_workspace=dbt_workspace,
                               host=host, port=int(port),
                               upstream_mode=upstream_mode, fallback_teacher_model=fallback_teacher_model,
                               max_context_tokens=max_context_tokens,
                               sml_results_dir=sml_results_dir,
                               max_steps=max_steps,
                               max_think_tokens=max_think_tokens,
                               read_only_files=read_only_files,
                               observation_archive_dir=observation_archive_dir,
                               sql_unique_keys=sql_unique_keys)
    thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)
        if sml_results_dir is not None:
            srv.flush_sml_manifests(sml_results_dir)
