"""Tests for the Anthropic Messages <-> OpenAI chat-completions wire adapter.

Covers the pure conversion helpers and live ``openrouter_proxy`` HTTP round
trips (non-streaming, streaming SSE and ``count_tokens``).
"""

from __future__ import annotations

import http.server
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.anthropic_wire import (  # noqa: E402
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    is_anthropic_count_tokens_path,
    is_anthropic_messages_path,
    openai_to_anthropic_response,
)
from harness.proxy import openrouter_proxy  # noqa: E402


def _blocks_by_type(message):
    return {block.get('type'): block for block in message.get('content', [])
            if isinstance(block, dict)}


class TestAnthropicToOpenAIRequest(unittest.TestCase):
    def test_system_string(self):
        out = anthropic_to_openai_request({
            'model': 'claude-test',
            'system': 'You are helpful.',
            'max_tokens': 64,
            'messages': [{'role': 'user', 'content': 'Hi'}],
        })
        self.assertEqual(out['messages'][0]['role'], 'system')
        self.assertEqual(out['messages'][0]['content'], 'You are helpful.')
        self.assertEqual(out['messages'][1]['role'], 'user')
        self.assertEqual(out['messages'][1]['content'], 'Hi')

    def test_system_block_list(self):
        out = anthropic_to_openai_request({
            'model': 'claude-test',
            'system': [
                {'type': 'text', 'text': 'You are helpful.'},
                {'type': 'text', 'text': ' Be terse.'},
            ],
            'max_tokens': 64,
            'messages': [{'role': 'user', 'content': 'Hi'}],
        })
        system = out['messages'][0]
        self.assertEqual(system['role'], 'system')
        self.assertIn('You are helpful.', system['content'])
        self.assertIn('Be terse.', system['content'])

    def test_tool_result_then_text_blocks(self):
        out = anthropic_to_openai_request({
            'model': 'claude-test',
            'max_tokens': 64,
            'messages': [
                {'role': 'user', 'content': 'Weather in Paris?'},
                {'role': 'assistant', 'content': [
                    {'type': 'tool_use', 'id': 'call_1', 'name': 'get_weather',
                     'input': {'city': 'Paris'}},
                ]},
                {'role': 'user', 'content': [
                    {'type': 'tool_result', 'tool_use_id': 'call_1',
                     'content': 'sunny'},
                    {'type': 'text', 'text': 'thanks'},
                ]},
            ],
        })
        roles = [m['role'] for m in out['messages']]
        self.assertIn('tool', roles)
        self.assertEqual(roles[-1], 'user')
        tool_msg = next(m for m in out['messages'] if m['role'] == 'tool')
        self.assertEqual(tool_msg['tool_call_id'], 'call_1')
        self.assertEqual(tool_msg['content'], 'sunny')
        self.assertEqual(out['messages'][-1]['content'], 'thanks')

    def test_assistant_tool_use_becomes_tool_calls(self):
        out = anthropic_to_openai_request({
            'model': 'claude-test',
            'max_tokens': 64,
            'messages': [
                {'role': 'user', 'content': 'Weather in Paris?'},
                {'role': 'assistant', 'content': [
                    {'type': 'text', 'text': 'Let me check.'},
                    {'type': 'tool_use', 'id': 'call_1', 'name': 'get_weather',
                     'input': {'city': 'Paris'}},
                ]},
            ],
        })
        assistant = out['messages'][1]
        self.assertEqual(assistant['role'], 'assistant')
        self.assertIn('Let me check.', assistant.get('content') or '')
        calls = assistant['tool_calls']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['id'], 'call_1')
        self.assertEqual(calls[0]['type'], 'function')
        self.assertEqual(calls[0]['function']['name'], 'get_weather')
        self.assertEqual(json.loads(calls[0]['function']['arguments']),
                         {'city': 'Paris'})

    def test_tools_schema_and_tool_choice(self):
        tools = [{
            'name': 'get_weather',
            'description': 'Look up the weather',
            'input_schema': {
                'type': 'object',
                'properties': {'city': {'type': 'string'}},
                'required': ['city'],
            },
        }]
        base = {
            'model': 'claude-test',
            'max_tokens': 64,
            'messages': [{'role': 'user', 'content': 'Hi'}],
            'tools': tools,
        }
        out = anthropic_to_openai_request({**base, 'tool_choice': {'type': 'auto'}})
        fn = out['tools'][0]
        self.assertEqual(fn['type'], 'function')
        self.assertEqual(fn['function']['name'], 'get_weather')
        self.assertEqual(fn['function']['description'], 'Look up the weather')
        self.assertEqual(fn['function']['parameters'], tools[0]['input_schema'])
        self.assertEqual(out['tool_choice'], 'auto')

        out = anthropic_to_openai_request({**base, 'tool_choice': {'type': 'any'}})
        self.assertEqual(out['tool_choice'], 'required')

        out = anthropic_to_openai_request({
            **base, 'tool_choice': {'type': 'tool', 'name': 'get_weather'}})
        self.assertEqual(out['tool_choice'],
                         {'type': 'function', 'function': {'name': 'get_weather'}})

    def test_stop_sequences_map_to_stop(self):
        out = anthropic_to_openai_request({
            'model': 'claude-test',
            'max_tokens': 64,
            'stop_sequences': ['STOP', 'END'],
            'messages': [{'role': 'user', 'content': 'Hi'}],
        })
        self.assertEqual(out['stop'], ['STOP', 'END'])

    def test_path_helpers(self):
        self.assertTrue(is_anthropic_messages_path('/v1/messages'))
        self.assertFalse(is_anthropic_messages_path('/v1/messages/count_tokens'))
        self.assertTrue(is_anthropic_count_tokens_path('/v1/messages/count_tokens'))
        self.assertFalse(is_anthropic_count_tokens_path('/v1/messages'))
        self.assertGreater(estimate_anthropic_input_tokens({'x': 'y'}), 0)


class TestOpenAIToAnthropicResponse(unittest.TestCase):
    def test_text_reasoning_and_usage(self):
        out = openai_to_anthropic_response({
            'id': 'chatcmpl-1',
            'model': 'openai-model',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': 'Hello there',
                    'reasoning_content': 'I should greet the user.',
                },
                'finish_reason': 'stop',
            }],
            'usage': {'prompt_tokens': 12, 'completion_tokens': 5},
        }, requested_model='claude-test')
        self.assertEqual(out['type'], 'message')
        self.assertEqual(out['role'], 'assistant')
        self.assertEqual(out['model'], 'claude-test')
        blocks = _blocks_by_type(out)
        self.assertEqual(blocks['text']['text'], 'Hello there')
        self.assertEqual(blocks['thinking']['thinking'], 'I should greet the user.')
        self.assertEqual(out['stop_reason'], 'end_turn')
        self.assertEqual(out['usage']['input_tokens'], 12)
        self.assertEqual(out['usage']['output_tokens'], 5)

    def test_tool_calls_become_tool_use_blocks(self):
        out = openai_to_anthropic_response({
            'id': 'chatcmpl-2',
            'model': 'openai-model',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {
                            'name': 'get_weather',
                            'arguments': '{"city": "Paris"}',
                        },
                    }],
                },
                'finish_reason': 'tool_calls',
            }],
            'usage': {'prompt_tokens': 7, 'completion_tokens': 3},
        }, requested_model='claude-test')
        self.assertEqual(out['stop_reason'], 'tool_use')
        blocks = _blocks_by_type(out)
        self.assertIn('tool_use', blocks)
        self.assertEqual(blocks['tool_use']['name'], 'get_weather')
        self.assertEqual(blocks['tool_use']['input'], {'city': 'Paris'})
        self.assertEqual(blocks['tool_use']['id'], 'call_1')

    def test_length_finish_reason_maps_to_max_tokens(self):
        out = openai_to_anthropic_response({
            'id': 'chatcmpl-3',
            'choices': [{
                'index': 0,
                'message': {'role': 'assistant', 'content': 'truncated'},
                'finish_reason': 'length',
            }],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 9},
        }, requested_model='claude-test')
        self.assertEqual(out['stop_reason'], 'max_tokens')


class _FakeUpstreamHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    requests = []

    def log_message(self, *args):
        return

    def _read_body(self):
        length = int(self.headers.get('Content-Length') or '0')
        return self.rfile.read(length) if length > 0 else b''

    def do_POST(self):
        raw = self._read_body()
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = {}
        type(self).requests.append({
            'path': self.path,
            'headers': {k.lower(): v for k, v in self.headers.items()},
            'body': payload,
        })
        if payload.get('stream'):
            self._send_stream()
        else:
            self._send_json()

    def _send_json(self):
        body = json.dumps({
            'id': 'chatcmpl-live',
            'object': 'chat.completion',
            'model': 'fake-model',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': 'Let me check.',
                    'tool_calls': [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {
                            'name': 'get_weather',
                            'arguments': '{"city": "Paris"}',
                        },
                    }],
                },
                'finish_reason': 'tool_calls',
            }],
            'usage': {'prompt_tokens': 12, 'completion_tokens': 5},
        }).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def _send_stream(self):
        chunks = [
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [{
                'index': 0, 'delta': {'reasoning_content': 'Think first. '}}]},
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [{
                'index': 0, 'delta': {'content': 'Hello '}}]},
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [{
                'index': 0, 'delta': {'content': 'world'}}]},
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [{
                'index': 0, 'delta': {'tool_calls': [{
                    'index': 0,
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'get_weather', 'arguments': '{"city":'},
                }]}}]},
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [{
                'index': 0,
                'delta': {'tool_calls': [{
                    'index': 0,
                    'function': {'arguments': ' "Paris"}'},
                }]},
                'finish_reason': 'tool_calls'}]},
            {'id': 'gen-live', 'provider': 'FakeProvider', 'choices': [],
             'usage': {'prompt_tokens': 11, 'completion_tokens': 7,
                       'cost': 0.001}},
        ]
        payload = b''.join(
            b'data: ' + json.dumps(chunk).encode('utf-8') + b'\n\n'
            for chunk in chunks
        ) + b'data: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True


class _FakeUpstream:
    def __init__(self):
        self._server = http.server.ThreadingHTTPServer(
            ('127.0.0.1', 0), _FakeUpstreamHandler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={'poll_interval': 0.02},
            daemon=True,
        )

    @property
    def url(self):
        host, port = self._server.server_address[:2]
        return f'http://{host}:{port}'

    def __enter__(self):
        _FakeUpstreamHandler.requests = []
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def _post(url, payload, headers):
    body = json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(url, data=body, headers=headers, method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status, response.read(), response.headers


class TestLiveProxyRoundTrips(unittest.TestCase):
    def _proxy(self, upstream_url):
        return openrouter_proxy(
            lambda: None,
            upstream_url=upstream_url,
            request_timeout=15,
            default_model='fake-model',
            upstream_mode='openrouter',
        )

    def test_count_tokens_round_trip(self):
        with _FakeUpstream() as upstream, self._proxy(upstream.url) as proxy:
            host, port = proxy.server_address[:2]
            status, raw, _ = _post(
                f'http://{host}:{port}/v1/messages/count_tokens',
                {'model': 'claude-test',
                 'messages': [{'role': 'user', 'content': 'Hello'}]},
                {'Content-Type': 'application/json', 'x-api-key': 'sk-test'},
            )
            self.assertEqual(status, 200)
            data = json.loads(raw)
            self.assertIn('input_tokens', data)
            self.assertIsInstance(data['input_tokens'], int)
            self.assertGreater(data['input_tokens'], 0)
            self.assertEqual(_FakeUpstreamHandler.requests, [])

    def test_non_streaming_messages_round_trip(self):
        with _FakeUpstream() as upstream, self._proxy(upstream.url) as proxy:
            host, port = proxy.server_address[:2]
            status, raw, _ = _post(
                f'http://{host}:{port}/v1/messages',
                {
                    'model': 'claude-test',
                    'max_tokens': 64,
                    'messages': [{'role': 'user', 'content': 'Weather in Paris?'}],
                    'tools': [{
                        'name': 'get_weather',
                        'description': 'Look up the weather',
                        'input_schema': {'type': 'object',
                                          'properties': {'city': {'type': 'string'}}},
                    }],
                },
                {'Content-Type': 'application/json', 'x-api-key': 'sk-test'},
            )
            self.assertEqual(status, 200)

            self.assertEqual(len(_FakeUpstreamHandler.requests), 1)
            seen = _FakeUpstreamHandler.requests[0]
            self.assertTrue(seen['path'].endswith('/chat/completions'), seen['path'])
            self.assertEqual(seen['headers'].get('authorization'), 'Bearer sk-test')
            body = seen['body']
            self.assertTrue(body.get('messages'))
            self.assertEqual(body['messages'][0]['role'], 'user')
            self.assertNotIn('system', body['messages'][0])
            self.assertEqual(body['tools'][0]['type'], 'function')
            self.assertEqual(body['tools'][0]['function']['name'], 'get_weather')
            self.assertEqual(body['tools'][0]['function']['parameters'],
                             {'type': 'object',
                              'properties': {'city': {'type': 'string'}}})

            data = json.loads(raw)
            self.assertEqual(data['type'], 'message')
            self.assertEqual(data['role'], 'assistant')
            self.assertEqual(data['stop_reason'], 'tool_use')
            blocks = _blocks_by_type(data)
            self.assertIn('tool_use', blocks)
            self.assertEqual(blocks['tool_use']['name'], 'get_weather')
            self.assertEqual(blocks['tool_use']['input'], {'city': 'Paris'})
            self.assertEqual(data['usage']['input_tokens'], 12)
            self.assertEqual(data['usage']['output_tokens'], 5)

    def test_streaming_messages_round_trip(self):
        with _FakeUpstream() as upstream, self._proxy(upstream.url) as proxy:
            host, port = proxy.server_address[:2]
            status, raw, headers = _post(
                f'http://{host}:{port}/v1/messages',
                {
                    'model': 'claude-test',
                    'max_tokens': 64,
                    'stream': True,
                    'messages': [{'role': 'user', 'content': 'Weather in Paris?'}],
                },
                {'Content-Type': 'application/json', 'x-api-key': 'sk-test'},
            )
            self.assertEqual(status, 200)
            self.assertIn('event-stream', headers.get('Content-Type', ''))

            seen = _FakeUpstreamHandler.requests[0]
            self.assertTrue(seen['body'].get('stream'))
            self.assertEqual(seen['headers'].get('authorization'), 'Bearer sk-test')

            text = raw.decode('utf-8')
            events = []
            payloads = []
            for line in text.splitlines():
                if line.startswith('event: '):
                    events.append(line[len('event: '):].strip())
                elif line.startswith('data: '):
                    raw_json = line[len('data: '):].strip()
                    if raw_json and raw_json != '[DONE]':
                        payloads.append(json.loads(raw_json))

            delta_types = [
                payload.get('delta', {}).get('type')
                for payload in payloads
                if isinstance(payload.get('delta'), dict)
            ]
            observed = set(events) | {kind for kind in delta_types if kind}
            for required in (
                'message_start',
                'content_block_start',
                'thinking_delta',
                'text_delta',
                'input_json_delta',
                'content_block_stop',
                'message_delta',
                'message_stop',
            ):
                self.assertIn(required, observed)

            message_delta = next(p for p in payloads if p.get('type') == 'message_delta')
            self.assertEqual(message_delta['delta']['stop_reason'], 'tool_use')

            dumped = json.dumps(payloads)
            self.assertIn('Think first.', dumped)
            self.assertIn('Hello ', dumped)

            partial_json = ''.join(
                part.get('delta', {}).get('partial_json', '')
                for part in payloads
                if part.get('type') == 'content_block_delta'
                and isinstance(part.get('delta'), dict)
                and part['delta'].get('type') == 'input_json_delta'
            )
            self.assertTrue(partial_json)
            self.assertEqual(json.loads(partial_json), {'city': 'Paris'})

            summary = proxy.summary()
            self.assertEqual(len(summary['dispatched']), 1)
            dispatched = summary['dispatched'][0]
            self.assertEqual(dispatched['prompt_tokens'], 11)
            self.assertEqual(dispatched['completion_tokens'], 7)
            self.assertTrue(dispatched.get('completed'))

            # The request model differs from the proxy default model, so the
            # provider is pinned per model rather than as the global sticky
            # provider; accept either recording channel.
            sticky = proxy.sticky_provider
            if sticky is None:
                sticky = next(iter(proxy._sticky_by_model.values()), None)
            self.assertIsNotNone(sticky)
            self.assertEqual(str(sticky).lower(), 'fakeprovider')


if __name__ == '__main__':
    unittest.main()
