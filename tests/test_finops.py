"""Unit tests for finops window-read tracking and recoverable edit errors."""

import json
import tempfile
import unittest
from pathlib import Path

from harness.finops import (
    metrics,
    prior_cost,
    resolved_cost,
    settle_unsettled_run_for_operator,
    violation,
)


def _snap(messages):
    return {'cost': 0.0, 'messages': messages}


def _msg(parts):
    return ('assistant', {'cost': 0.0, 'finish': 'stop', 'content': parts})


def _read(path, offset, limit=50, content=None):
    state = {'status': 'completed', 'input': {'path': path, 'offset': offset, 'limit': limit}}
    if content is not None:
        state['content'] = content
    return {'type': 'tool', 'name': 'read', 'state': state}


def _edit(path, status='completed', error=None):
    return {
        'type': 'tool', 'name': 'edit',
        'state': {'status': status, 'input': {'path': path, 'oldString': 'a', 'newString': 'b'},
                  **({'error': error} if error else {})},
    }


class TestWindowReads(unittest.TestCase):
    def test_paging_distinct_windows_not_blocked(self):
        # 8 distinct (offset, limit) chunks across turns: legitimate paging.
        msgs = [_msg([_read('/a.py', o)]) for o in (1, 100, 200, 300, 400, 500, 600, 700)]
        m = metrics(_snap(msgs))
        self.assertEqual(m['file_reads'], 8)
        self.assertEqual(m['window_reads'], 1)  # each distinct window seen once
        self.assertIsNone(violation(m, 1e9, 25))

    def test_same_window_repeated_blocked(self):
        msgs = [_msg([_read('/a.py', 1, 50, content=f'v{i}')]) for i in range(4)]
        m = metrics(_snap(msgs))
        self.assertEqual(m['window_reads'], 4)
        self.assertEqual(violation(m, 1e9, 25), 'repeated_file_read_without_write')

    def test_edit_resets_read_counters_for_path(self):
        msgs = [_msg([_read('/a.py', 1), _read('/a.py', 100)]) for _ in range(3)]
        msgs.append(_msg([_edit('/a.py')]))
        m = metrics(_snap(msgs))
        self.assertEqual(m['file_reads'], 0)
        self.assertEqual(m['window_reads'], 0)


class TestRecoverableEditErrors(unittest.TestCase):
    def _snap_with(self, parts):
        return _snap([_msg(parts)])

    def test_recoverable_then_read_then_edit_no_block(self):
        mid = [_edit('/a.py', status='error', error='Could not find oldString'),
               _edit('/a.py', status='error', error='Found 2 matches'),
               _read('/a.py', 1)]
        m = metrics(self._snap_with(mid))
        # 2 recoverable errors do not trip 'repeated_tool_error' (threshold 3).
        self.assertEqual(m['recoverable_errors'], 2)
        self.assertIsNone(violation(m, 1e9, 25))
        full = mid + [_edit('/a.py')]
        m = metrics(self._snap_with(full))
        self.assertEqual(m['recoverable_errors'], 0)
        self.assertEqual(m['window_reads'], 0)

    def test_three_recoverable_errors_block(self):
        parts = [_edit('/a.py', status='error', error='Could not find oldString') for _ in range(3)]
        m = metrics(self._snap_with(parts))
        self.assertEqual(m['recoverable_errors'], 3)
        self.assertEqual(violation(m, 1e9, 25), 'repeated_tool_error')

    def test_two_non_recoverable_errors_block(self):
        parts = [_edit('/a.py', status='error', error='Permission denied'),
                 _edit('/a.py', status='error', error='Permission denied')]
        m = metrics(self._snap_with(parts))
        self.assertEqual(m['errors'], 2)
        self.assertEqual(m['recoverable_errors'], 0)
        self.assertEqual(violation(m, 1e9, 25), 'repeated_tool_error')

class TestNewStallCounters(unittest.TestCase):
    def test_write_edit_calls_and_steps_since_last_edit(self):
        msgs = [
            _msg([_read('/a.py', 1)]),          # turn 1: first completed read -> baseline 0
            _msg([_read('/a.py', 100)]),        # turn 2: non-edit turn -> 1
            _msg([_edit('/a.py')]),             # turn 3: edit -> reset to 0
            _msg([_read('/a.py', 200)]),        # turn 4 -> 1
            _msg([]),                           # turn 5: no tools -> 2
        ]
        m = metrics(_snap(msgs))
        self.assertEqual(m['write_edit_calls'], 1)
        self.assertEqual(m['steps_since_last_edit'], 2)
        self.assertEqual(m['reasoning_only_streak'], 1)

    def test_no_edit_steps_since_last_edit_tracks_reads(self):
        msgs = [_msg([_read('/a.py', o)]) for o in (1, 100, 200)]
        msgs.append(_msg([]))
        m = metrics(_snap(msgs))
        self.assertEqual(m['write_edit_calls'], 0)
        # first read turn starts at 0; 3 subsequent turns (2 reads + 1 empty) increment
        self.assertEqual(m['steps_since_last_edit'], 3)

    def test_multiple_write_edit_calls_counted(self):
        msgs = [_msg([_edit('/a.py')]), _msg([_edit('/b.py')]), _msg([_edit('/c.py')])]
        m = metrics(_snap(msgs))
        self.assertEqual(m['write_edit_calls'], 3)
        self.assertEqual(m['steps_since_last_edit'], 0)

    def test_four_reasoning_turns_block(self):
        msgs = [_msg([]) for _ in range(4)]
        m = metrics(_snap(msgs))
        self.assertEqual(m['reasoning_only_streak'], 4)
        self.assertEqual(violation(m, 1e9, 25), 'reasoning_stall_no_tool_call')

    def test_tool_turn_resets_reasoning_streak(self):
        msgs = [_msg([]) for _ in range(3)]
        msgs.append(_msg([_read('/a.py', 1)]))
        msgs.extend(_msg([]) for _ in range(3))
        m = metrics(_snap(msgs))
        self.assertEqual(m['reasoning_only_streak'], 3)
        self.assertIsNone(violation(m, 1e9, 25))


class TestH99FinopsSyntheticRejectionsAndObsReads(unittest.TestCase):
    def _completed_tool(self, name, out_text):
        return {
            'type': 'tool', 'name': name,
            'state': {'status': 'completed',
                      'input': {'path': '/a.py', 'oldString': 'a', 'newString': 'b'},
                      'output': out_text},
        }

    def _v2_completed_tool(self, name, out_text):
        return {
            'type': 'tool', 'name': name,
            'state': {'status': 'completed',
                      'input': {'path': '/a.py', 'oldString': 'a', 'newString': 'b'},
                      'content': [{'type': 'text', 'text': out_text}]},
        }

    def test_v1_v2_synthetic_rejections_count_as_errors(self):
        cases = [
            ('harness_multiedit', '[HARNESS MULTIEDIT REJECTED] Edit #1 had 0 matches'),
            ('harness_apply_patch', '[HARNESS PATCH ROLLED BACK] anchor not found'),
            ('harness_multiedit', '[HARNESS MULTIEDIT ERROR] Permission denied: /a.py'),
            ('harness_apply_patch', 'Failed to read /a.py before patching'),
        ]
        for variant, maker in (('v1', self._completed_tool), ('v2', self._v2_completed_tool)):
            for name, out_text in cases:
                with self.subTest(variant=variant, tool=name):
                    msgs = [_msg([_read('/a.py', 1)]),
                            _msg([maker(name, out_text)])]
                    m = metrics(_snap(msgs))
                    # Recoverable or keyed-error, but never a real edit and
                    # never a wipe of earlier window reads.
                    self.assertEqual(m['write_edit_calls'], 0)
                    self.assertEqual(m['recoverable_errors'] + m['errors'], 1)
                    self.assertEqual(m['window_reads'], 1)

    def test_distinct_non_recoverable_messages_do_not_collide(self):
        a = '[HARNESS MULTIEDIT ERROR] Permission denied: /a.py'
        b = '[HARNESS MULTIEDIT ERROR] Permission denied: /b.py'
        # Same turn: distinct out_text keys stay separate (max per key = 1);
        # two identical messages accumulate to 2 because keying is on out_text.
        msgs = [_msg([self._completed_tool('harness_multiedit', a),
                      self._completed_tool('harness_multiedit', b),
                      self._completed_tool('harness_multiedit', a)]),
                ]
        m = metrics(_snap(msgs))
        self.assertEqual(m['write_edit_calls'], 0)
        self.assertEqual(m['errors'], 2)

    def test_observation_slice_reads_reset_after_real_edit(self):
        obs_paths = ('/tmp/hb-abc123def456/observations/obs_0123456789abcdef.txt',
                     '/private/tmp/hb-abc123def456/observations/obs_0123456789abcdef.txt')
        msgs = [_msg([_read(p, 1)]) for p in obs_paths]
        msgs.append(_msg([_edit('/a.py')]))
        m = metrics(_snap(msgs))
        self.assertEqual(m['write_edit_calls'], 1)
        self.assertEqual(m['file_reads'], 0)
        self.assertEqual(m['window_reads'], 0)


class TestH100OperatorSettlement(unittest.TestCase):
    def _make_run(self, state, task_id, result, requests=None):
        run_dir = Path(state) / 'runs' / task_id.replace('/', '_')
        run_dir.mkdir(parents=True)
        (run_dir / 'result.json').write_text(json.dumps(result) + '\n')
        if requests is not None:
            (run_dir / 'requests.json').write_text(json.dumps(requests) + '\n')
        return run_dir

    def _settle(self, run_dir, state, fetch=None):
        return settle_unsettled_run_for_operator(
            run_dir, verified_by='operator', mapping_source='manual_audit',
            state=state, fetch=fetch)

    def test_already_reconciled_returns_cost_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            result = {'task_id': 't-a', 'session_id': 's-a', 'status': 'blocked',
                      'cost': 0.03}
            run_dir = self._make_run(state, 't-a', result)
            before = (run_dir / 'result.json').read_text()
            out = self._settle(run_dir, state)
            self.assertTrue(out['already_reconciled'])
            self.assertEqual(out['cost'], 0.03)
            self.assertEqual((run_dir / 'result.json').read_text(), before)

    def test_dead_pending_run_without_ledger_settles_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            result = {'task_id': 't-b', 'session_id': None, 'status': 'pending',
                      'observed_cost': None}
            run_dir = self._make_run(state, 't-b', result)
            out = self._settle(run_dir, state)
            self.assertNotIn('already_reconciled', out)
            updated = json.loads((run_dir / 'result.json').read_text())
            self.assertEqual(updated['status'], 'blocked')
            self.assertEqual(updated['reason'], 'orphaned_supervisor')
            self.assertEqual(resolved_cost(run_dir / 'result.json', updated), 0.01)
            self.assertEqual(prior_cost(state, 't-b'), 0.01)

    def test_in_flight_row_with_local_cost_settles_via_conservative_step_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            result = {'task_id': 't-c', 'session_id': 's-c', 'status': 'blocked',
                      'observed_cost': 0.005}
            requests = {'session_id': 's-c', 'requests': [
                {'ordinal': 1, 'state': 'in_flight', 'cost': 0.005}]}
            run_dir = self._make_run(state, 't-c', result, requests)
            record = self._settle(run_dir, state)
            self.assertEqual(record['cost'], 0.01)
            self.assertEqual(record['billing'][0]['resolution'], 'conservative_step_cap')

    def test_unfinished_billing_response_falls_back_to_operator_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            result = {'task_id': 't-d', 'session_id': 's-d', 'status': 'blocked'}
            requests = {'session_id': 's-d', 'requests': [
                {'ordinal': 1, 'state': 'in_flight', 'cost': None,
                 'provider_request_ids': ['gen-abc123_-XYZ']}]}
            run_dir = self._make_run(state, 't-d', result, requests)

            def fake_fetch(gid):
                return {'id': gid, 'total_cost': None, 'finish_reason': None,
                        'native_finish_reason': None}

            record = self._settle(run_dir, state, fetch=fake_fetch)
            bill = record['billing'][0]
            self.assertEqual(bill['resolution'], 'operator_aborted_stream_cap')
            self.assertEqual(bill['id'], 'gen-abc123_-XYZ')
            self.assertGreaterEqual(record['cost'], 0.01)


if __name__ == '__main__':
    unittest.main()
