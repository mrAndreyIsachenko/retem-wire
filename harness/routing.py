"""OpenRouter model routing policy.

Ported from `.tools/opencode_guard.py`: provider preference routing,
per-model reasoning / max_tokens caps, and the late-turn and error-recovery
reasoning budgets applied to chat completion payloads before dispatch.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

# Canonical OpenRouter provider slugs: display-name keys are collapsed to the
# slug used in provider routing orders (e.g. 'Z.AI' / 'zai' -> 'z-ai').
_PROVIDER_SLUG_ALIASES = {
    'zai': 'z-ai',
    'novita': 'novita',
    'siliconflow': 'siliconflow',
    'gmicloud': 'gmicloud',
    'baseten': 'baseten',
    'deepinfra': 'deepinfra',
    'coreweave': 'coreweave',
    'chutes': 'chutes',
    'featherless': 'featherless',
    'nearai': 'near-ai',
    'inferencenet': 'inference-net',
    'openinference': 'open-inference',
    'paretoinference': 'pareto-inference',
    'particleai': 'particle-ai',
    'sailresearch': 'sail-research',
}


def canonicalize_provider_slug(provider: str) -> str:
    """Normalize an OpenRouter provider name/slug into its canonical slug."""
    if not isinstance(provider, str):
        return ''
    name = provider.strip()
    if not name:
        return ''
    compact = re.sub(r'[^a-z0-9]+', '', name.lower())
    if compact in _PROVIDER_SLUG_ALIASES:
        return _PROVIDER_SLUG_ALIASES[compact]
    return re.sub(r'[\s._]+', '-', name.lower()).strip('-')


DEFAULT_MODEL = 'openrouter/deepseek/deepseek-v4.1-flash-1214'
TEACHER_MODELS = {
    'qwen/qwen3-coder',
    'moonshotai/kimi-k2.5',
    'qwen/qwen-2.5-72b-instruct',
    'deepseek/deepseek-r1',
}
CODEX_MINI_MODEL = 'openrouter/openai/gpt-5.1-codex-mini'
DEEPSEEK_PRO_MODEL = 'openrouter/deepseek/deepseek-v4-pro-0813'
DEFAULT_REPAIR_MODEL = 'openrouter/deepseek/deepseek-v4.1-flash-1214'
SMART_MODEL = 'openrouter/z-ai/glm-5.3'
DEFAULT_DIFF_CRITIC_MODEL = DEFAULT_REPAIR_MODEL
MODELS = {
    DEFAULT_MODEL,
    'openrouter/z-ai/glm-5.3-flash',
    'openrouter/z-ai/glm-5.1',
    'openrouter/deepseek/deepseek-v4.1-flash-1214',
    'openrouter/deepseek/deepseek-v4.1-flash-1017',
    DEEPSEEK_PRO_MODEL,
    CODEX_MINI_MODEL,
    'openrouter/z-ai/glm-5.3',
    'openrouter/z-ai/glm-5.3-flashx',
}
FP8_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'sort': 'throughput',
    'allow_fallbacks': True,
}
GLM_53_FLASH_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'order': ['z-ai', 'novita', 'siliconflow', 'gmicloud'],
    'ignore': ['baseten'],
    'allow_fallbacks': True,
}
GLM_51_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'order': ['chutes', 'z-ai', 'siliconflow'],
    'allow_fallbacks': True,
}
TENET_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'order': ['featherless', 'chutes', 'novita', 'deepinfra'],
    'allow_fallbacks': True,
}
SMART_TIER_MODELS = frozenset({
    CODEX_MINI_MODEL,
    DEEPSEEK_PRO_MODEL,
    'openrouter/z-ai/glm-5.3',
    'openrouter/z-ai/glm-5.3-flashx',
    'openrouter/z-ai/glm-5.1',
})
GPT_51_CODEX_MINI_PROVIDER_ROUTING = {'allow_fallbacks': True}
GLM_53_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'order': ['novita', 'siliconflow', 'tenstorrent'],
    'allow_fallbacks': True,
}
GLM_53_FLASHX_PROVIDER_ROUTING = {
    'quantizations': ['fp8', 'bf16', 'fp16'],
    'order': ['z-ai'],
    'allow_fallbacks': True,
}
MODEL_PROVIDER_PREFS = {
    'openrouter/z-ai/glm-5.3-flash': GLM_53_FLASH_PROVIDER_ROUTING,
    'openrouter/z-ai/glm-5.1': GLM_51_PROVIDER_ROUTING,
    'openrouter/deepseek/deepseek-v4.1-flash-1214': FP8_PROVIDER_ROUTING,
    'openrouter/deepseek/deepseek-v4.1-flash-1017': FP8_PROVIDER_ROUTING,
    DEEPSEEK_PRO_MODEL: FP8_PROVIDER_ROUTING,
    CODEX_MINI_MODEL: GPT_51_CODEX_MINI_PROVIDER_ROUTING,
    'openrouter/z-ai/glm-5.3': GLM_53_PROVIDER_ROUTING,
    'openrouter/z-ai/glm-5.3-flashx': GLM_53_FLASHX_PROVIDER_ROUTING,
}
DEFAULT_REASONING_MAX_TOKENS = 2048
LATE_TURN_REASONING_MAX_TOKENS = 1536
LATE_TURN_START = 3
QUIET_LATE_TURN_REASONING_MAX_TOKENS = 1280
ERROR_RECOVERY_REASONING_MAX_TOKENS = 2048
ERROR_RECOVERY_MAX_TOKENS_CAP = 12288
ERROR_SIGNAL_SUBSTRINGS = ('[AST PREFLIGHT ERROR',
                           'Traceback (most recent call last)', 'SyntaxError',
                           'FAILED ', 'AssertionError',
                           'could not be parsed as JSON', '[HARNESS_EDIT_HINT',
                           '[COT INTEGRITY WARNING', '[SLOP GUARD WARNING')
SMART_REASONING_MAX_TOKENS = 4096
SMART_LATE_TURN_REASONING_MAX_TOKENS = 2560
SMART_QUIET_LATE_TURN_REASONING_MAX_TOKENS = 2048
SMART_ERROR_RECOVERY_REASONING_MAX_TOKENS = 4096
SMART_MAX_TOKENS_CAP = 12288
GLM_51_REASONING_MAX_TOKENS = SMART_REASONING_MAX_TOKENS
DEFAULT_MAX_TOKENS_CAP = 8192
GLM_51_MAX_TOKENS_CAP = SMART_MAX_TOKENS_CAP
MODEL_REQUEST_CAPS = {
    'openrouter/z-ai/glm-5.3-flash': {
        'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
        'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP,
    },
    'openrouter/deepseek/deepseek-v4.1-flash-1214': {
        'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
        'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP,
    },
    'openrouter/deepseek/deepseek-v4.1-flash-1017': {
        'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
        'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP,
    },
    **{
        model: {
            'reasoning_max_tokens': SMART_REASONING_MAX_TOKENS,
            'late_turn_reasoning_max_tokens': SMART_LATE_TURN_REASONING_MAX_TOKENS,
            'quiet_late_turn_reasoning_max_tokens': SMART_QUIET_LATE_TURN_REASONING_MAX_TOKENS,
            'error_recovery_reasoning_max_tokens': SMART_ERROR_RECOVERY_REASONING_MAX_TOKENS,
            'max_tokens_cap': SMART_MAX_TOKENS_CAP,
        }
        for model in SMART_TIER_MODELS
    },
    **{
        key: {
            'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
            'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP,
        }
        for m in TEACHER_MODELS
        for key in (m, f'openrouter/{m}')
    },
}

DEFAULT_PROVIDER_HEALTH_TTL_SECONDS = 600.0


def _message_text(message):
    """Flatten one chat message to text for error-signal substring matching."""
    if not isinstance(message, dict):
        return ''
    chunks = []

    def _collect(value):
        if isinstance(value, str):
            chunks.append(value)
        elif isinstance(value, dict):
            for key in ('text', 'content'):
                child = value.get(key)
                if isinstance(child, str):
                    chunks.append(child)
                elif isinstance(child, list):
                    for part in child:
                        _collect(part)
        elif isinstance(value, list):
            for part in value:
                _collect(part)

    _collect(message.get('content'))
    return '\n'.join(chunks)


def is_local_or_sml_model(model: str | None) -> bool:
    """Return True for local / SML / Tenet identifiers that must not use cloud routing."""
    if not isinstance(model, str):
        return False
    name = model.strip()
    if name.startswith('openrouter/'):
        name = name[len('openrouter/'):]
    return name.startswith(('tenet-', 'sml-', 'local/', 'gguf/', 'vllm/',
                            'mr-andrey-isachenko/tenet-'))


def select_escalated_model(
    messages,
    *,
    current_model: str | None,
    fallback_teacher_model: str | None = None,
    error_turn_threshold: int = 2,
) -> str | None:
    """Escalate to ``fallback_teacher_model`` when recent messages hit repeated error signals."""
    if not fallback_teacher_model or not isinstance(messages, list):
        return current_model
    window = max(8, error_turn_threshold * 3) if error_turn_threshold > 0 else len(messages)
    recent = messages[-window:] if window > 0 else []
    signals = (*ERROR_SIGNAL_SUBSTRINGS, '[SQL GUARD ERROR')
    error_count = sum(
        1 for msg in recent
        if isinstance(msg, dict) and any(sig in _message_text(msg) for sig in signals)
    )
    if error_count >= error_turn_threshold:
        return fallback_teacher_model
    return current_model


_EFFORT_TO_CANONICAL = {
    'minimal': 'low',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'high',
}
_EFFORT_LOCAL_BUDGET = {'low': 512, 'medium': 1536, 'high': 4096}


def normalize_reasoning_effort(payload: dict, *, local_upstream: bool = False,
                               upstream_mode: str = 'openrouter') -> bool:
    """Normalize ``reasoning_effort`` / ``reasoning.effort`` for the upstream."""
    changed = False
    top_effort = payload.pop('reasoning_effort', None)
    if top_effort is not None:
        changed = True
    r_obj = payload.get('reasoning')
    nested_effort = r_obj.get('effort') if isinstance(r_obj, dict) else None
    raw_effort = nested_effort if nested_effort is not None else top_effort
    if raw_effort is None or not isinstance(raw_effort, str) or not raw_effort.strip():
        return changed
    eff = raw_effort.strip().lower()
    if eff in ('none', 'off', 'disable', 'disabled'):
        new_r = {**(r_obj if isinstance(r_obj, dict) else {}), 'enabled': False}
        new_r.pop('effort', None)
        new_r.pop('max_tokens', None)
        payload['reasoning'] = new_r
        if local_upstream and upstream_mode in ('vllm', 'sglang', 'llamacpp'):
            ctk = payload.get('chat_template_kwargs')
            payload['chat_template_kwargs'] = {
                **(ctk if isinstance(ctk, dict) else {}),
                'enable_thinking': False,
                'thinking': False,
            }
            if upstream_mode == 'llamacpp':
                payload.setdefault('reasoning_budget', 0)
        return True
    if eff in _EFFORT_TO_CANONICAL:
        canon = _EFFORT_TO_CANONICAL[eff]
        if local_upstream and upstream_mode in ('vllm', 'sglang', 'llamacpp'):
            payload['reasoning'] = {'max_tokens': _EFFORT_LOCAL_BUDGET[canon]}
            if upstream_mode == 'llamacpp':
                payload.setdefault('reasoning_budget', _EFFORT_LOCAL_BUDGET[canon])
            changed = True
        else:
            new_r = {**(r_obj if isinstance(r_obj, dict) else {}), 'effort': canon}
            new_r.pop('max_tokens', None)
            if new_r != r_obj:
                payload['reasoning'] = new_r
                changed = True
    return changed


def apply_provider_routing(body, path, *, default_model=None, turn_index=1, reasoning_max_tokens=None,
                           degraded_providers=None, sticky_provider=None,
                           upstream_mode: str = "openrouter",
                           fallback_teacher_model: str | None = None,
                           allow_escalation: bool = True) -> bytes:
    if upstream_mode not in ("openrouter", "vllm", "sglang", "openai", "llamacpp"):
        raise ValueError(f"unsupported upstream_mode: {upstream_mode!r}")
    if not body or not path.rstrip('/').endswith(('/chat/completions', '/responses')):
        return body
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return body
    if not isinstance(payload, dict):
        return body
    raw_model = payload.get('model') if isinstance(payload.get('model'), str) else default_model
    if not isinstance(raw_model, str) or not raw_model:
        return body
    changed = False
    selected_model = (
        select_escalated_model(
            payload.get('messages'),
            current_model=raw_model,
            fallback_teacher_model=fallback_teacher_model,
        )
        if allow_escalation
        else raw_model
    )
    if selected_model and selected_model != raw_model:
        payload['model'] = selected_model
        raw_model = selected_model
        changed = True
    canonical = raw_model if raw_model.startswith('openrouter/') else 'openrouter/' + raw_model
    bare_model = raw_model[len('openrouter/'):] if raw_model.startswith('openrouter/') else raw_model
    is_tenet_model = bare_model.startswith(('tenet-', 'mr-andrey-isachenko/tenet-'))
    routing_prefs = MODEL_PROVIDER_PREFS.get(canonical)
    if routing_prefs is None and is_tenet_model and upstream_mode == "openrouter":
        routing_prefs = TENET_PROVIDER_ROUTING
    if upstream_mode == "openrouter" and routing_prefs is not None:
        desired_provider = json.loads(json.dumps(routing_prefs))
        degraded = {canonicalize_provider_slug(p)
                    for p in (degraded_providers or set())
                    if isinstance(p, str) and canonicalize_provider_slug(p)}
        if degraded and isinstance(desired_provider.get('order'), list):
            order = desired_provider['order']
            healthy = [p for p in order if canonicalize_provider_slug(p) not in degraded]
            demoted = [p for p in order if canonicalize_provider_slug(p) in degraded]
            desired_provider['order'] = healthy + demoted
            # Degraded providers not listed in ``order`` (e.g. fallback-only
            # providers OpenRouter may pick with allow_fallbacks) must be
            # ignored explicitly, otherwise OpenRouter can still route to
            # them when no ordered provider is available.
            ignored = [p for p in desired_provider.get('ignore') or [] if isinstance(p, str)]
            ignored_slugs = {canonicalize_provider_slug(p) for p in ignored}
            order_slugs = {canonicalize_provider_slug(p) for p in desired_provider['order']}
            for p in sorted(degraded - order_slugs):
                if p not in ignored_slugs:
                    ignored.append(p)
                    ignored_slugs.add(p)
            if ignored:
                desired_provider['ignore'] = ignored
        elif degraded:
            # No explicit order (e.g. FP8 throughput sort): fold degraded
            # providers into the ignore list so OpenRouter skips them.
            ignored = [p for p in desired_provider.get('ignore') or [] if isinstance(p, str)]
            ignored_slugs = {canonicalize_provider_slug(p) for p in ignored}
            for p in sorted(degraded):
                if p not in ignored_slugs:
                    ignored.append(p)
                    ignored_slugs.add(p)
            desired_provider['ignore'] = ignored
        sticky = (canonicalize_provider_slug(sticky_provider)
                  if isinstance(sticky_provider, str) and sticky_provider.strip() else None)
        if sticky and sticky not in degraded:
            if isinstance(desired_provider.get('order'), list):
                order = desired_provider['order']
                healthy = [p for p in order
                           if canonicalize_provider_slug(p) not in degraded
                           and canonicalize_provider_slug(p) != sticky]
                demoted = [p for p in order if canonicalize_provider_slug(p) in degraded]
                desired_provider['order'] = [sticky] + healthy + demoted
            else:
                # No explicit order (e.g. FP8 throughput sort): pin the provider by
                # replacing sort with a single-entry order so OpenRouter keeps the
                # KV-cached provider for subsequent turns.
                desired_provider['order'] = [sticky]
                desired_provider.pop('sort', None)
        if payload.get('provider') != desired_provider:
            payload['provider'] = desired_provider
            changed = True
    local_upstream = upstream_mode in ("vllm", "sglang", "openai", "llamacpp")
    if normalize_reasoning_effort(payload, local_upstream=local_upstream,
                                  upstream_mode=upstream_mode):
        changed = True
    apply_caps = (
        canonical in MODEL_PROVIDER_PREFS
        or (is_tenet_model and upstream_mode == "openrouter")
        or upstream_mode in ("vllm", "sglang", "openai", "llamacpp")
        or reasoning_max_tokens is not None
        or fallback_teacher_model is not None
    )
    if local_upstream:
        # Local/SML upstreams keep the default reasoning budget; smart-tier
        # reasoning caps only apply to the OpenRouter control-plane path.
        caps = {'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
                'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP}
    elif canonical in MODEL_REQUEST_CAPS:
        caps = MODEL_REQUEST_CAPS[canonical]
    elif is_tenet_model and upstream_mode == "openrouter":
        caps = {'reasoning_max_tokens': DEFAULT_REASONING_MAX_TOKENS,
                'max_tokens_cap': DEFAULT_MAX_TOKENS_CAP}
    else:
        caps = None
    if caps is not None and apply_caps:
        if reasoning_max_tokens is not None:
            rmax = reasoning_max_tokens
        elif turn_index >= LATE_TURN_START and caps.get('reasoning_max_tokens'):
            base = caps['reasoning_max_tokens']
            messages = payload.get('messages')
            recent = ([m for m in messages[-2:] if isinstance(m, dict)]
                      if isinstance(messages, list) else [])
            error_hit = any(any(sig in _message_text(m) for sig in ERROR_SIGNAL_SUBSTRINGS)
                            for m in recent)
            last = recent[-1] if recent else None
            tool_result_last = False
            if isinstance(last, dict):
                if last.get('role') == 'tool':
                    tool_result_last = True
                elif isinstance(last.get('content'), list) and any(
                        isinstance(part, dict) and part.get('type') == 'tool_result'
                        for part in last['content']):
                    tool_result_last = True
            if error_hit:
                rmax = min(base, caps.get('error_recovery_reasoning_max_tokens',
                                          ERROR_RECOVERY_REASONING_MAX_TOKENS))
            elif tool_result_last and turn_index >= 4:
                rmax = min(base, caps.get('quiet_late_turn_reasoning_max_tokens',
                                          QUIET_LATE_TURN_REASONING_MAX_TOKENS))
            else:
                rmax = min(base, caps.get('late_turn_reasoning_max_tokens',
                                          LATE_TURN_REASONING_MAX_TOKENS))
        else:
            rmax = caps.get('reasoning_max_tokens')
        if rmax:
            if 'reasoning' not in payload:
                payload['reasoning'] = {'max_tokens': rmax}
                changed = True
            elif (isinstance(payload.get('reasoning'), dict)
                  and 'max_tokens' not in payload['reasoning']
                  and 'effort' not in payload['reasoning']
                  and payload['reasoning'].get('enabled') is not False):
                payload['reasoning'] = {**payload['reasoning'], 'max_tokens': rmax}
                changed = True
        if local_upstream and reasoning_max_tokens is not None:
            if reasoning_max_tokens == 0:
                if upstream_mode in ("vllm", "sglang", "llamacpp"):
                    ctk = payload.get('chat_template_kwargs')
                    payload['chat_template_kwargs'] = {
                        **(ctk if isinstance(ctk, dict) else {}),
                        'enable_thinking': False,
                        'thinking': False,
                    }
                    changed = True
                    if upstream_mode == "llamacpp":
                        payload.setdefault('reasoning_budget', 0)
            elif reasoning_max_tokens > 0:
                ctk = payload.get('chat_template_kwargs')
                ctk = dict(ctk) if isinstance(ctk, dict) else {}
                if upstream_mode in ("vllm", "sglang"):
                    ctk['thinking_budget'] = reasoning_max_tokens
                    if reasoning_max_tokens <= 1024 and 'thinking_level' not in ctk:
                        ctk['thinking_level'] = 'low'
                    payload['chat_template_kwargs'] = ctk
                    changed = True
                elif upstream_mode == "llamacpp":
                    payload.setdefault('reasoning_budget', reasoning_max_tokens)
                    ctk['thinking_budget'] = reasoning_max_tokens
                    payload['chat_template_kwargs'] = ctk
                    changed = True
        mcap = caps.get('max_tokens_cap')
        if mcap:
            cur_max = payload.get('max_tokens')
            messages = payload.get('messages')
            last_text = (
                _message_text(messages[-1]).lower()
                if isinstance(messages, list) and messages
                and isinstance(messages[-1], dict) else ''
            )
            if ('could not be parsed as json' in last_text
                    or 'tool call json arguments were malformed or truncated' in last_text):
                mcap = max(mcap or 0, ERROR_RECOVERY_MAX_TOKENS_CAP)
                if cur_max != mcap:
                    payload['max_tokens'] = mcap
                    changed = True
            elif cur_max is None or (type(cur_max) is int and cur_max > mcap):
                payload['max_tokens'] = mcap
                changed = True
    if canonical.startswith('openrouter/openai/gpt-5') and 'temperature' in payload:
        del payload['temperature']
        changed = True
    return json.dumps(payload).encode('utf-8') if changed else body


def is_smart_tier_model(model: str | None) -> bool:
    """Return True for smart-tier models (teacher-class or explicit smart set)."""
    if not isinstance(model, str):
        return False
    name = model.strip()
    if not name:
        return False
    if is_local_or_sml_model(name):
        return False
    canonical = name if name.startswith('openrouter/') else 'openrouter/' + name
    if canonical in SMART_TIER_MODELS:
        return True
    bare = canonical[len('openrouter/'):]
    return bare in TEACHER_MODELS or canonical in TEACHER_MODELS


def select_diff_critic_model(worker_model: str | None) -> str:
    """Pick a cross-family critic model distinct from the worker's family."""
    if isinstance(worker_model, str) and 'deepseek/' in worker_model:
        return 'openrouter/z-ai/glm-5.3-flash'
    return DEFAULT_DIFF_CRITIC_MODEL


def _sticky_model_key(model: str | None) -> str:
    """Canonical sticky-store key for ``model`` ('_default' when absent)."""
    if not isinstance(model, str) or not model.strip():
        return '_default'
    m = model.strip()
    return m if m.startswith('openrouter/') else 'openrouter/' + m


def _model_uses_ordered_routing(model: str | None) -> bool:
    """True iff ``model`` routes via an explicit provider order.

    Throughput-sorted models (no explicit ``order`` list, e.g.
    deepseek-v4.1-flash-1214) must never keep a sticky provider across
    tasks or processes.
    """
    if model is None or not isinstance(model, str) or not model.strip():
        return True
    prefs = MODEL_PROVIDER_PREFS.get(_sticky_model_key(model))
    if isinstance(prefs, dict) and not (isinstance(prefs.get('order'), list)
                                       and prefs['order']):
        return False
    return True


def _primary_provider_for_model(model: str | None) -> str | None:
    """Return the model's preferred primary provider slug from routing prefs."""
    if not isinstance(model, str) or not model.strip():
        return None
    m = model.strip()
    canonical = m if m.startswith('openrouter/') else 'openrouter/' + m
    prefs = MODEL_PROVIDER_PREFS.get(canonical)
    if (isinstance(prefs, dict) and isinstance(prefs.get('order'), list)
            and prefs['order']):
        return canonicalize_provider_slug(prefs['order'][0])
    return None


class ProviderHealthStore:
    """Persistent TTL store for degraded providers and sticky provider pins.

    JSON structure on disk::

        {'degraded': {provider: expiry_epoch},
         'sticky': {model_or_default: {'provider': name,
                                       'expiry': expiry_epoch}}}

    Thread-safe via an instance lock; process-safe via read-modify-write
    from disk plus atomic temp-file + ``os.replace`` persistence, so
    concurrent workers never observe a partially written store.
    """

    def __init__(self, path: str | Path, *, ttl_seconds: float = DEFAULT_PROVIDER_HEALTH_TTL_SECONDS):
        self.path = Path(path)
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()

    @staticmethod
    def _now(now: float | None) -> float:
        return time.time() if now is None else float(now)

    def _load(self) -> dict:
        """Read the on-disk store, tolerating a missing or corrupt file."""
        try:
            with self.path.open('r', encoding='utf-8') as handle:
                raw = json.load(handle)
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        degraded = raw.get('degraded')
        sticky = raw.get('sticky')
        canonical_degraded: dict[str, float] = {}
        if isinstance(degraded, dict):
            for key, value in degraded.items():
                if not isinstance(value, (int, float)):
                    continue
                slug = canonicalize_provider_slug(str(key))
                if not slug:
                    continue
                canonical_degraded[slug] = max(canonical_degraded.get(slug, 0.0),
                                               float(value))
        canonical_sticky: dict[str, dict] = {}
        if isinstance(sticky, dict):
            for key, value in sticky.items():
                if not isinstance(value, dict):
                    continue
                if isinstance(value.get('provider'), str):
                    value = {**value, 'provider': canonicalize_provider_slug(value['provider'])}
                canonical = (str(key) if str(key) == '_default'
                             else _sticky_model_key(str(key)))
                # Later entries win on alias collisions; dict assignment
                # keeps the most recently loaded (canonical/newer) value.
                canonical_sticky[canonical] = value
        return {
            'degraded': canonical_degraded,
            'sticky': canonical_sticky,
        }

    def _persist(self, state: dict) -> None:
        """Atomically write the store: temp file in the same dir + replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent),
                                        prefix=self.path.name + '.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(state, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def active_degraded(self, *, now: float | None = None) -> set[str]:
        """Providers still inside their degradation TTL; prunes expired rows."""
        with self._lock:
            moment = self._now(now)
            state = self._load()
            expired = [p for p, expiry in state['degraded'].items() if expiry <= moment]
            if expired:
                for provider in expired:
                    state['degraded'].pop(provider, None)
                self._persist(state)
            return set(state['degraded'])

    def mark_degraded(self, provider: str, *, now: float | None = None) -> None:
        """Record ``provider`` as degraded for the TTL and drop its sticky pins."""
        provider = canonicalize_provider_slug(provider)
        if not provider:
            return
        with self._lock:
            moment = self._now(now)
            state = self._load()
            state['degraded'][provider] = moment + self.ttl_seconds
            stale = [key for key, entry in state['sticky'].items()
                     if isinstance(entry, dict) and entry.get('provider') == provider]
            for key in stale:
                state['sticky'].pop(key, None)
            self._persist(state)

    def get_sticky(self, model: str | None = None, *, now: float | None = None) -> str | None:
        """Sticky provider for ``model`` (or the default key), unless degraded."""
        with self._lock:
            moment = self._now(now)
            key = _sticky_model_key(model)
            state = self._load()
            # Throughput-sorted models never keep sticky pins: drop any
            # existing entry (canonical or legacy alias) immediately.
            if not _model_uses_ordered_routing(model):
                stale_keys = [k for k, entry in state['sticky'].items()
                              if isinstance(entry, dict)
                              and _sticky_model_key(str(k)) == key]
                if stale_keys:
                    for k in stale_keys:
                        state['sticky'].pop(k, None)
                    self._persist(state)
                return None
            entry = state['sticky'].get(key)
            if not isinstance(entry, dict):
                return None
            if float(entry.get('expiry', 0)) <= moment:
                state['sticky'].pop(key, None)
                self._persist(state)
                return None
            provider = entry.get('provider')
            if not isinstance(provider, str) or not provider:
                return None
            provider = canonicalize_provider_slug(provider)
            if not provider:
                return None
            if any(p == provider and expiry > moment
                   for p, expiry in state['degraded'].items()):
                return None
            # Once the model's primary provider recovers, a fallback provider
            # must never stay sticky across tasks.
            primary = _primary_provider_for_model(model)
            if primary and provider != primary:
                primary_degraded = any(p == primary and expiry > moment
                                       for p, expiry in state['degraded'].items())
                if not primary_degraded:
                    state['sticky'].pop(key, None)
                    self._persist(state)
                    return None
            return provider

    def set_sticky(self, provider: str, model: str | None = None, *,
                   now: float | None = None) -> None:
        """Pin ``provider`` for ``model`` (or the default key) if it is healthy."""
        provider = canonicalize_provider_slug(provider)
        if not provider:
            return
        if not _model_uses_ordered_routing(model):
            # Throughput-sorted models must not persist sticky pins.
            return
        with self._lock:
            moment = self._now(now)
            state = self._load()
            primary = _primary_provider_for_model(model)
            # Ignore a fallback pin only while the primary provider is
            # HEALTHY; a fallback provider MUST be pinnable when the primary
            # is currently degraded.
            if (primary and provider != primary
                    and not any(p == primary and expiry > moment
                                for p, expiry in state['degraded'].items())):
                return
            if any(p == provider and expiry > moment
                   for p, expiry in state['degraded'].items()):
                return
            key = _sticky_model_key(model)
            state['sticky'][key] = {'provider': provider,
                                    'expiry': moment + self.ttl_seconds}
            self._persist(state)
