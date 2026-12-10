"""Anthropic Messages API <-> OpenAI chat-completions wire adapter.

Stdlib only (``json``, ``re``, ``uuid``): no third-party dependencies. Lets an
Anthropic SDK / Claude Code client talk to the guard proxy while the upstream
still speaks OpenAI chat completions.
"""

import json
import re
import uuid

__all__ = [
    'AnthropicSSEStreamAdapter',
    'anthropic_to_openai_request',
    'estimate_anthropic_input_tokens',
    'is_anthropic_count_tokens_path',
    'is_anthropic_messages_path',
    'openai_to_anthropic_response',
]

_COUNT_TOKENS_SUFFIX = re.compile(r'/messages/count_tokens$')
_MESSAGES_SUFFIX = re.compile(r'/messages$')

_STOP_REASON_MAP = {
    'tool_calls': 'tool_use',
    'function_call': 'tool_use',
    'length': 'max_tokens',
    'stop': 'end_turn',
}


def _clean_path(path: str) -> str:
    """Strip query/fragment and trailing slashes from a request path."""
    raw = (path or '').split('?', 1)[0].split('#', 1)[0]
    return raw.rstrip('/')


def is_anthropic_messages_path(path: str) -> bool:
    """True for ``/v1/messages`` style paths (not count_tokens)."""
    return bool(_MESSAGES_SUFFIX.search(_clean_path(path)))


def is_anthropic_count_tokens_path(path: str) -> bool:
    """True for ``/v1/messages/count_tokens`` style paths."""
    return bool(_COUNT_TOKENS_SUFFIX.search(_clean_path(path)))


def estimate_anthropic_input_tokens(payload: dict) -> int:
    """Fast deterministic input-token estimate for ``count_tokens``."""
    try:
        serialized = json.dumps(payload if isinstance(payload, dict) else {},
                                ensure_ascii=False)
    except (TypeError, ValueError):
        serialized = '{}'
    return max(1, len(serialized) // 4)


def _join_text_blocks(value) -> str:
    """Join an Anthropic text block list (or a bare string) into one string."""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ''
    parts = []
    for block in value:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get('text'), str):
            parts.append(block['text'])
    return ''.join(parts)


def _render_tool_result_content(content) -> str:
    """Render Anthropic ``tool_result.content`` as a plain OpenAI string."""
    if isinstance(content, str):
        return content
    if content is None:
        return ''
    if isinstance(content, list):
        texts = []
        others = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and isinstance(block.get('text'), str):
                texts.append(block['text'])
            else:
                others.append(block)
        if texts:
            return ''.join(texts)
        try:
            return json.dumps(others, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(others)
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def _convert_tools(tools):
    """Map Anthropic tool declarations to OpenAI function tools."""
    if not isinstance(tools, list):
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get('function'), dict):
            converted.append(tool)
            continue
        name = tool.get('name')
        if not isinstance(name, str) or not name:
            continue
        schema = tool.get('input_schema')
        converted.append({
            'type': 'function',
            'function': {
                'name': name,
                'description': tool.get('description') or '',
                'parameters': schema if isinstance(schema, dict) else {
                    'type': 'object', 'properties': {}},
            },
        })
    return converted


def _convert_tool_choice(choice):
    """Map Anthropic ``tool_choice`` dicts to OpenAI equivalents."""
    if not isinstance(choice, dict):
        return None
    kind = choice.get('type')
    if kind == 'auto':
        return 'auto'
    if kind == 'none':
        return 'none'
    if kind == 'any':
        return 'required'
    if kind == 'tool' and isinstance(choice.get('name'), str):
        return {'type': 'function', 'function': {'name': choice['name']}}
    return None


def anthropic_to_openai_request(payload: dict) -> dict:
    """Translate an Anthropic ``/v1/messages`` body into a chat-completions body."""
    out = {}
    if not isinstance(payload, dict):
        return out
    if 'model' in payload:
        out['model'] = payload['model']
    if isinstance(payload.get('stream'), bool):
        out['stream'] = payload['stream']
    for key in ('temperature', 'top_p', 'max_tokens'):
        if key in payload:
            out[key] = payload[key]
    stop = payload.get('stop_sequences')
    if isinstance(stop, list) and stop:
        out['stop'] = stop

    messages = []
    system_text = _join_text_blocks(payload.get('system'))
    if system_text:
        messages.append({'role': 'system', 'content': system_text})

    for item in payload.get('messages') or []:
        if not isinstance(item, dict):
            continue
        role = item.get('role') or 'user'
        content = item.get('content')
        if isinstance(content, str):
            messages.append({'role': role, 'content': content})
            continue
        if not isinstance(content, list):
            messages.append({'role': role, 'content': ''})
            continue
        if role == 'assistant':
            texts = []
            tool_calls = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get('type')
                if btype == 'text' and isinstance(block.get('text'), str):
                    texts.append(block['text'])
                elif btype == 'tool_use':
                    call_id = block.get('id') or f'toolu_{uuid.uuid4().hex[:16]}'
                    args = block.get('input')
                    tool_calls.append({
                        'id': call_id,
                        'type': 'function',
                        'function': {
                            'name': block.get('name') or '',
                            'arguments': json.dumps(
                                args if args is not None else {},
                                separators=(',', ':'), ensure_ascii=False),
                        },
                    })
            message = {'role': 'assistant',
                       'content': ''.join(texts) if texts else None}
            if tool_calls:
                message['tool_calls'] = tool_calls
            messages.append(message)
            continue
        # user turn: tool results first, then any free text
        tool_messages = []
        texts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get('type')
            if btype == 'tool_result':
                tool_messages.append({
                    'role': 'tool',
                    'tool_call_id': block.get('tool_use_id') or '',
                    'content': _render_tool_result_content(block.get('content')),
                })
            elif btype == 'text' and isinstance(block.get('text'), str):
                texts.append(block['text'])
        messages.extend(tool_messages)
        if texts or not tool_messages:
            messages.append({'role': 'user', 'content': ''.join(texts)})

    out['messages'] = messages
    tools = _convert_tools(payload.get('tools'))
    if tools is not None:
        out['tools'] = tools
    tool_choice = _convert_tool_choice(payload.get('tool_choice'))
    if tool_choice is not None:
        out['tool_choice'] = tool_choice
    if out.get('stream') is True:
        out.setdefault('stream_options', {'include_usage': True})
    return out


def openai_to_anthropic_response(obj: dict, *, requested_model: str = '') -> dict:
    """Translate an OpenAI chat-completions response object into a Messages result."""
    if isinstance(obj, dict) and 'error' in obj and 'choices' not in obj:
        err = obj.get('error')
        message = err.get('message') if isinstance(err, dict) else err
        return {'type': 'error',
                'error': {'type': 'api_error', 'message': str(message)}}
    obj = obj if isinstance(obj, dict) else {}
    choices = obj.get('choices')
    choice0 = (choices or [{}])[0] if isinstance(choices, list) else {}
    msg = choice0.get('message') if isinstance(choice0.get('message'), dict) else {}

    content = []
    reasoning = msg.get('reasoning') or msg.get('reasoning_content')
    if isinstance(reasoning, str) and reasoning:
        content.append({'type': 'thinking', 'thinking': reasoning})
    text = msg.get('content')
    if isinstance(text, str) and text:
        content.append({'type': 'text', 'text': text})
    for call in msg.get('tool_calls') or []:
        if not isinstance(call, dict):
            continue
        fn = call.get('function') if isinstance(call.get('function'), dict) else {}
        try:
            parsed = json.loads(fn.get('arguments') or '{}')
        except (TypeError, ValueError):
            parsed = {}
        content.append({
            'type': 'tool_use',
            'id': call.get('id') or f'toolu_{uuid.uuid4().hex[:16]}',
            'name': fn.get('name') or '',
            'input': parsed,
        })
    if not content:
        content.append({'type': 'text', 'text': ''})

    finish = choice0.get('finish_reason')
    stop_reason = _STOP_REASON_MAP.get(finish, 'end_turn')
    usage = obj.get('usage') if isinstance(obj.get('usage'), dict) else {}
    try:
        input_tokens = int(usage.get('prompt_tokens') or usage.get('input_tokens') or 0)
    except (TypeError, ValueError):
        input_tokens = 0
    try:
        output_tokens = int(usage.get('completion_tokens')
                            or usage.get('output_tokens') or 0)
    except (TypeError, ValueError):
        output_tokens = 0
    return {
        'id': obj.get('id') or f'msg_{uuid.uuid4().hex[:20]}',
        'type': 'message',
        'role': 'assistant',
        'model': requested_model or obj.get('model') or 'unknown',
        'content': content,
        'stop_reason': stop_reason,
        'stop_sequence': None,
        'usage': {'input_tokens': input_tokens, 'output_tokens': output_tokens},
    }


def _map_stop_reason(finish_reason) -> str:
    return _STOP_REASON_MAP.get(finish_reason, 'end_turn')


class AnthropicSSEStreamAdapter:
    """Incrementally translate OpenAI chat-completion SSE into Anthropic events."""

    def __init__(self, *, requested_model: str = ''):
        self.requested_model = requested_model
        self.message_id = f'msg_{uuid.uuid4().hex[:20]}'
        self.started = False
        self.finished = False
        self.block_index = -1
        self.block_kind = None
        self.tool_key = None
        self.stop_reason = 'end_turn'
        self.input_tokens = 0
        self.output_tokens = 0

    @staticmethod
    def _frame(event: str, data: dict) -> bytes:
        return (f'event: {event}\ndata: '
                f'{json.dumps(data, ensure_ascii=False)}\n\n').encode('utf-8')

    def _model(self, obj):
        model = obj.get('model') if isinstance(obj, dict) else None
        return self.requested_model or (model if isinstance(model, str) and model
                                        else 'unknown')

    def _start(self, obj) -> bytes:
        if self.started:
            return b''
        self.started = True
        return self._frame('message_start', {
            'type': 'message_start',
            'message': {
                'id': self.message_id,
                'type': 'message',
                'role': 'assistant',
                'model': self._model(obj),
                'content': [],
                'stop_reason': None,
                'stop_sequence': None,
                'usage': {'input_tokens': self.input_tokens, 'output_tokens': 0},
            },
        })

    def _ensure_block(self, kind, key=None, *, tool_id=None, name=None) -> bytes:
        if self.block_kind == kind and (kind != 'tool_use' or self.tool_key == key):
            return b''
        parts = []
        if self.block_kind is not None:
            parts.append(self._frame('content_block_stop', {
                'type': 'content_block_stop', 'index': self.block_index}))
        self.block_index += 1
        self.block_kind = kind
        self.tool_key = key
        if kind == 'thinking':
            block = {'type': 'thinking', 'thinking': ''}
        elif kind == 'text':
            block = {'type': 'text', 'text': ''}
        else:
            block = {
                'type': 'tool_use',
                'id': tool_id or f'toolu_{uuid.uuid4().hex[:16]}',
                'name': name or '',
                'input': {},
            }
        parts.append(self._frame('content_block_start', {
            'type': 'content_block_start',
            'index': self.block_index,
            'content_block': block,
        }))
        return b''.join(parts)

    def _delta(self, delta: dict) -> bytes:
        return self._frame('content_block_delta', {
            'type': 'content_block_delta',
            'index': self.block_index,
            'delta': delta,
        })

    def feed_line(self, raw_line: bytes) -> bytes:
        """Translate one upstream SSE line; returns Anthropic SSE bytes or ``b''``."""
        if self.finished or not raw_line:
            return b''
        line = (raw_line.decode('utf-8', 'replace')
                if isinstance(raw_line, (bytes, bytearray)) else str(raw_line))
        stripped = line.strip()
        if not stripped:
            return b''
        if stripped.startswith(':'):
            return b': keepalive\n\n'
        if not stripped.startswith('data:'):
            return b''
        data = stripped[5:].strip()
        if not data:
            return b''
        if data == '[DONE]':
            return self.finish()
        try:
            obj = json.loads(data)
        except (TypeError, ValueError):
            return b''
        if not isinstance(obj, dict):
            return b''

        if obj.get('error'):
            err = obj.get('error')
            message = err.get('message') if isinstance(err, dict) else err
            self.finished = True
            return self._frame('error', {
                'type': 'error',
                'error': {'type': 'api_error', 'message': str(message)},
            })

        usage = obj.get('usage') if isinstance(obj.get('usage'), dict) else {}
        try:
            prompt_tokens = usage.get('prompt_tokens')
            if prompt_tokens is None:
                prompt_tokens = usage.get('input_tokens')
            if isinstance(prompt_tokens, (int, float)):
                self.input_tokens = int(prompt_tokens)
            completion_tokens = usage.get('completion_tokens')
            if completion_tokens is None:
                completion_tokens = usage.get('output_tokens')
            if isinstance(completion_tokens, (int, float)):
                self.output_tokens = int(completion_tokens)
        except (TypeError, ValueError):
            pass

        parts = [self._start(obj)]

        choices = obj.get('choices')
        choice = (choices or [{}])[0] if isinstance(choices, list) else {}
        choice = choice if isinstance(choice, dict) else {}
        delta = choice.get('delta') if isinstance(choice.get('delta'), dict) else {}

        reasoning = delta.get('reasoning') or delta.get('reasoning_content')
        if isinstance(reasoning, str) and reasoning:
            parts.append(self._ensure_block('thinking'))
            parts.append(self._delta({'type': 'thinking_delta',
                                      'thinking': reasoning}))

        text = delta.get('content')
        if isinstance(text, str) and text:
            parts.append(self._ensure_block('text'))
            parts.append(self._delta({'type': 'text_delta', 'text': text}))

        calls = delta.get('tool_calls')
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get('function') if isinstance(call.get('function'), dict) else {}
                key = call.get('index', 0)
                parts.append(self._ensure_block(
                    'tool_use', key,
                    tool_id=call.get('id'),
                    name=fn.get('name') or ''))
                args = fn.get('arguments')
                if isinstance(args, str) and args:
                    parts.append(self._delta({'type': 'input_json_delta',
                                              'partial_json': args}))

        finish = choice.get('finish_reason')
        if isinstance(finish, str) and finish:
            self.stop_reason = _map_stop_reason(finish)
        return b''.join(parts)

    def finish(self) -> bytes:
        """Close the message; idempotent and safe after an error event."""
        if self.finished:
            return b''
        self.finished = True
        if not self.started:
            return b''
        parts = []
        if self.block_kind is not None:
            parts.append(self._frame('content_block_stop', {
                'type': 'content_block_stop', 'index': self.block_index}))
            self.block_kind = None
        parts.append(self._frame('message_delta', {
            'type': 'message_delta',
            'delta': {'stop_reason': self.stop_reason, 'stop_sequence': None},
            'usage': {'output_tokens': self.output_tokens},
        }))
        parts.append(self._frame('message_stop', {'type': 'message_stop'}))
        return b''.join(parts)
