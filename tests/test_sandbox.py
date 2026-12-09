import os
import sys
import unittest

from harness.sandbox import (config_for, infer_read_only_companion_files,
                             is_seatbelt_available, render_guard_plugin,
                             stage_guard_plugin, verify_permissions, worker_env)


def make_task(directory, files):
    return {'task_id': 't1', 'directory': str(directory), 'files': [str(f) for f in files],
            'mode': 'code', 'model': 'openrouter/z-ai/glm-5.3-flash',
            'max_steps': 16, 'prompt': 'do work'}


class IsolationSandboxTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.run_dir = os.path.realpath(self._td.name)

    def test_sandbox_root_path_is_short(self):
        from harness.sandbox import sandbox_root_for
        root = sandbox_root_for(self.run_dir)
        self.assertLess(len(str(root)), 30)
        self.assertTrue(str(root).startswith('/tmp/hb-'))

    def test_stage_creates_dirs_and_env(self):
        from harness.sandbox import stage_isolation_sandbox
        env = stage_isolation_sandbox(self.run_dir)
        for key, sub in (('TMPDIR', 'tmp'), ('PYTHONUSERBASE', 'python-user'),
                         ('NPM_CONFIG_PREFIX', 'npm-global')):
            self.assertIn(f'/{sub}', env[key])
            self.assertTrue(os.path.isdir(env[key]))

    def test_cleanup_removes_sandbox(self):
        from harness.sandbox import cleanup_isolation_sandbox, sandbox_root_for, stage_isolation_sandbox
        stage_isolation_sandbox(self.run_dir)
        self.assertTrue(sandbox_root_for(self.run_dir).is_dir())
        cleanup_isolation_sandbox(self.run_dir)
        self.assertFalse(sandbox_root_for(self.run_dir).exists())


def rules_for(task):
    return config_for(task)['agents']['guarded_worker']['permissions']


def effective_effect(rules, action, resource):
    matching = [r for r in rules
                if r.get('action') in (action, '*')
                and _fnmatch(resource, r.get('resource', ''))]
    if not matching:
        return None
    return matching[-1].get('effect')


def _fnmatch(resource, pattern):
    import fnmatch
    return fnmatch.fnmatchcase(resource, pattern)


class ConfigForTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.task_dir = os.path.realpath(self._td.name)
        self.main_file = os.path.join(self.task_dir, 'src.py')
        with open(self.main_file, 'w') as fh:
            fh.write('x = 1\n')
        self.task = make_task(self.task_dir, [self.main_file])

    def test_sibling_files_readable_but_edit_restricted(self):
        sibling = os.path.join(self.task_dir, 'sibling.txt')
        rules = rules_for(self.task)
        self.assertEqual(effective_effect(rules, 'read', sibling), 'allow')
        self.assertEqual(effective_effect(rules, 'read', self.task_dir), 'allow')
        self.assertEqual(effective_effect(rules, 'edit', sibling), 'deny')
        self.assertEqual(effective_effect(rules, 'edit', self.main_file), 'allow')

    def test_sensitive_files_denied_for_read_and_edit(self):
        rules = rules_for(self.task)
        names = ['.env', '.env.local', 'key.pem', 'priv.key',
                 'credentials.json', 'my_secret.txt']
        for name in names:
            direct = os.path.join(self.task_dir, name)
            nested = os.path.join(self.task_dir, 'sub', name)
            for path in (direct, nested):
                self.assertEqual(effective_effect(rules, 'read', path), 'deny',
                                 f'read should be denied for {path}')
                self.assertEqual(effective_effect(rules, 'edit', path), 'deny',
                                 f'edit should be denied for {path}')

    def test_safe_env_templates_readable(self):
        rules = rules_for(self.task)
        for name in ('.env.example', '.env.sample', '.env.template'):
            direct = os.path.join(self.task_dir, name)
            nested = os.path.join(self.task_dir, 'sub', name)
            for path in (direct, nested):
                self.assertEqual(effective_effect(rules, 'read', path), 'allow',
                                 f'read should be allowed for {path}')

    def test_snapshot_disabled(self):
        self.assertIs(config_for(self.task).get('snapshot'), False)

    def test_verify_permissions_accepts_generated_config(self):
        payload = {'data': [{'id': 'guarded_worker',
                             'steps': self.task['max_steps'],
                             'permissions': rules_for(self.task)}]}
        verify_permissions(payload, self.task)

    def test_config_for_allows_isolation_sandbox_reads(self):
        rules = rules_for(self.task)
        self.assertEqual(effective_effect(rules, 'read', '/tmp/hb-abc123def456/tmp/foo.txt'), 'allow')


class WorkerEnvTests(unittest.TestCase):
    def test_default_output_token_max(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            env = worker_env(td)
            self.assertEqual(env['OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX'], '64000')
            self.assertEqual(env['PWD'], str(td))

    def test_caller_override_preserved(self):
        import tempfile
        saved = os.environ.get('OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX')
        try:
            os.environ['OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX'] = '1234'
            with tempfile.TemporaryDirectory() as td:
                env = worker_env(td)
                self.assertEqual(env['OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX'], '1234')
        finally:
            if saved is None:
                os.environ.pop('OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX', None)
            else:
                os.environ['OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX'] = saved


class GuardPluginTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.task_dir = os.path.realpath(self._td.name)
        self.main_file = os.path.join(self.task_dir, 'src.py')
        with open(self.main_file, 'w') as fh:
            fh.write('x = 1\n')
        self.task = make_task(self.task_dir, [self.main_file])

    def test_render_guard_plugin_contents(self):
        src = render_guard_plugin()
        self.assertIn('tool.execute.after', src)
        self.assertIn('py_compile', src)
        self.assertIn('JSON.parse', src)
        self.assertIn('[HARNESS EDIT HINT]', src)
        self.assertIn('id: "harness.guard"', src)
        self.assertIn('server: harnessGuardPlugin', src)
        self.assertIn('api.tool.hook("execute.after"', src)

    def test_stage_guard_plugin_creates_file(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            path = stage_guard_plugin(td)
            self.assertEqual(path, __import__('pathlib').Path(td) / '.opencode' / 'plugin' / 'harness_guard.ts')
            self.assertTrue(path.is_file())
            self.assertIn('tool.execute.after', path.read_text())
            self.assertTrue((Path(td) / '.opencode' / 'plugin' / 'package.json').is_file())

    def test_config_for_with_run_dir_registers_plugin_uri(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            cfg = config_for(self.task, run_dir=Path(td))
            plugins = cfg.get('plugin')
            self.assertIsInstance(plugins, list)
            expected = str((Path(td) / '.opencode' / 'plugin').resolve())
            self.assertIn(expected, plugins)
            self.assertTrue((Path(td) / '.opencode' / 'plugin' / 'harness_guard.ts').is_file())

    def test_live_opencode_cli_loads_guard_plugin_without_load_error(self):
        import json
        import tempfile
        import time
        from pathlib import Path
        cli = '/Applications/OpenCode.app/Contents/Resources/opencode-cli'
        log_dir = Path.home() / '.local/share/opencode/log'
        if not Path(cli).is_file():
            self.skipTest('live opencode-cli not present')
        if sys.platform == 'darwin' and not is_seatbelt_available():
            self.skipTest('running inside outer Seatbelt sandbox; cannot write '
                          '~/.local/share/opencode/log')
        import subprocess
        sizes_before = (
            {p: p.stat().st_size for p in log_dir.glob('*.log')}
            if log_dir.is_dir() else {}
        )
        with tempfile.TemporaryDirectory() as td:
            td_real = Path(os.path.realpath(td))
            cfg = config_for(self.task, run_dir=td_real)
            cfg_path = td_real / 'opencode.json'
            cfg_path.write_text(
                json.dumps({'$schema': 'https://opencode.ai/config.json', 'plugin': cfg['plugin']}),
                encoding='utf-8')
            proc = subprocess.run([cli, 'debug', 'agents', '--standalone', '--print-logs'],
                                  cwd=str(td_real),
                                  env={**os.environ, 'OPENCODE_CONFIG': str(cfg_path)},
                                  capture_output=True, timeout=60)
            time.sleep(0.3)
            parts = []
            for stream in (proc.stdout, proc.stderr):
                if isinstance(stream, bytes):
                    parts.append(stream.decode('utf-8', errors='replace'))
                elif stream:
                    parts.append(stream)
            if log_dir.is_dir():
                for p in log_dir.glob('*.log'):
                    before = sizes_before.get(p, 0)
                    if p.stat().st_size > before:
                        parts.append(
                            p.read_bytes()[before:].decode('utf-8', errors='replace'))
            output = '\n'.join(parts)
            self.assertIn('harness_guard.ts', output)
            self.assertNotIn('PluginModule.LoadError', output)
            self.assertNotIn('configured plugin path must be a directory', output)

    def test_config_for_without_run_dir_backward_compatible(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            task = make_task(td, [td + '/src.py'])
            cfg = config_for(task)
            self.assertNotIn('plugin', cfg)
            self.assertIn('agents', cfg)


class InferReadOnlyCompanionTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.task_dir = os.path.realpath(self._td.name)

    def _write(self, rel):
        path = os.path.join(self.task_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            fh.write('\n')
        return path

    def test_conftest_ancestors_included_for_test_targets(self):
        test_file = self._write('tests/test_mod.py')
        conftest = self._write('tests/conftest.py')
        conftest_top = self._write('conftest.py')
        mod = self._write('mod.py')
        result = infer_read_only_companion_files([test_file], directory=self.task_dir)
        self.assertIn(conftest, result)
        self.assertIn(conftest_top, result)
        self.assertIn(mod, result)

    def test_conftest_respects_max_files_and_seen(self):
        test_file = self._write('tests/test_mod.py')
        conftest = self._write('tests/conftest.py')
        self._write('conftest.py')
        result = infer_read_only_companion_files([test_file], directory=self.task_dir, max_files=1)
        self.assertEqual(result, [conftest])

    def test_non_test_files_get_no_conftest(self):
        src = self._write('src.py')
        self._write('conftest.py')
        result = infer_read_only_companion_files([src], directory=self.task_dir)
        self.assertEqual(result, [])

    def test_conftest_outside_directory_excluded(self):
        import tempfile
        outer = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__('shutil').rmtree(outer, ignore_errors=True))
        inner = os.path.join(outer, 'proj')
        os.makedirs(os.path.join(inner, 'tests'), exist_ok=True)
        test_file = os.path.join(inner, 'tests', 'test_mod.py')
        with open(test_file, 'w') as fh:
            fh.write('\n')
        with open(os.path.join(inner, 'tests', 'conftest.py'), 'w') as fh:
            fh.write('\n')
        with open(os.path.join(outer, 'conftest.py'), 'w') as fh:
            fh.write('\n')
        result = infer_read_only_companion_files([test_file], directory=inner)
        self.assertIn(os.path.join(inner, 'tests', 'conftest.py'), result)
        self.assertNotIn(os.path.join(outer, 'conftest.py'), result)


class GuardPluginFilesHintTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.task_dir = os.path.realpath(self._td.name)
        self.main_file = os.path.join(self.task_dir, 'src.py')
        with open(self.main_file, 'w') as fh:
            fh.write('x = 1\n')

    def test_render_with_files_lists_editable_and_read_only(self):
        ro = os.path.join(self.task_dir, 'ro.py')
        src = render_guard_plugin(allowed_files=[self.main_file], read_only_files=[ro])
        self.assertIn('[HARNESS READ GUARD]', src)
        self.assertIn(self.main_file, src)
        self.assertIn(ro, src)
        self.assertIn('[HARNESS EDIT HINT]', src)
        self.assertIn('indexOf', src)

    def test_render_without_files_has_generic_hint(self):
        src = render_guard_plugin()
        self.assertIn('[HARNESS READ GUARD]', src)
        self.assertIn('Use only the allowed files specified in the prompt', src)
        self.assertIn('[HARNESS EDIT HINT]', src)

    def test_config_for_forwards_files_to_staged_plugin(self):
        ro = os.path.join(self.task_dir, 'ro.py')
        with open(ro, 'w') as fh:
            fh.write('\n')
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            task = make_task(self.task_dir, [self.main_file])
            task['read_only_files'] = [ro]
            cfg = config_for(task, run_dir=Path(td))
            staged = (Path(td) / '.opencode' / 'plugin' / 'harness_guard.ts').read_text()
            self.assertIn(self.main_file, staged)
            self.assertIn(ro, staged)
            self.assertIn('[HARNESS READ GUARD]', staged)
            self.assertIn('plugin', cfg)

    def test_render_includes_h85_h86_markers(self):
        src = render_guard_plugin(allowed_files=[self.main_file])
        self.assertIn('[HARNESS AUTO-APPLIED NORMALIZED EDIT]', src)
        self.assertIn('[HARNESS IN-LOOP SEMANTIC LINT]', src)

    def test_stage_guard_plugin_forwards_files(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            stage_guard_plugin(td, allowed_files=[self.main_file])
            staged = Path(td) / '.opencode' / 'plugin' / 'harness_guard.ts'
            self.assertIn(self.main_file, staged.read_text())


class CheckPythonUndefinedNamesTests(unittest.TestCase):
    def test_catches_undefined_name_missing_import_and_typo(self):
        from harness.guards import check_python_undefined_names
        self.assertTrue(any('os' in msg for msg in check_python_undefined_names('os.path.join("a", "b")\n')))
        src = 'def f():\n    return re.compile("x")\n'
        self.assertTrue(any('re' in msg for msg in check_python_undefined_names(src)))
        src = 'value = 1\nprint(valuee)\n'
        self.assertTrue(any('valuee' in msg for msg in check_python_undefined_names(src)))

    def test_allows_valid_names(self):
        from harness.guards import check_python_undefined_names
        valid = (
            # local + builtins
            'def f(x):\n    y = x + 1\n    return len(str(y))\n',
            # enclosing scope
            'def outer():\n    a = 1\n    def inner():\n        return a\n    return inner()\n',
            # plain import + from import
            'import json\nfrom pathlib import Path\nprint(json.dumps({}), Path("."))\n',
        )
        for src in valid:
            self.assertEqual(check_python_undefined_names(src), [], src)

    def test_ignores_type_checking_and_star_and_future_annotations(self):
        from harness.guards import check_python_undefined_names
        src = 'from __future__ import annotations\nfrom typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from collections import OrderedDict\n\ndef f(x: OrderedDict) -> None:\n    return None\n'
        self.assertEqual(check_python_undefined_names(src), [])
        src = 'from os import *\ndef f():\n    return getcwd()\n'
        self.assertEqual(check_python_undefined_names(src), [])


class ConcurrentReadOnlyCompanionTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(os.path.realpath(self._td.name))
        self.repo = self.root / 'repo'
        self.state = self.root / 'state'
        self.repo.mkdir()
        (self.repo / 'tests').mkdir()
        self.state.mkdir()
        self.test_file = self.repo / 'tests' / 'test_mod.py'
        self.mod_file = self.repo / 'mod.py'
        self.test_file.write_text('def test_ok():\n    assert True\n', encoding='utf-8')
        self.mod_file.write_text('VALUE = 1\n', encoding='utf-8')

    def _write_sibling_run(self, run_name, *, task_id, status, files, started_at=None, duration_seconds=None):
        import json
        import time
        run_dir = self.state / 'runs' / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        res = {
            'task_id': task_id,
            'status': status,
            'started_at': time.time() if started_at is None else started_at,
        }
        if duration_seconds is not None:
            res['duration_seconds'] = duration_seconds
        (run_dir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
        (run_dir / 'task.json').write_text(json.dumps({'task_id': task_id, 'files': [str(f) for f in files]}),
                                           encoding='utf-8')
        return run_dir

    def _run_model_task(self, task_dict, model_side_effect):
        import json
        import sys
        from contextlib import nullcontext
        from unittest import mock
        from harness.sandbox import run_task

        task_path = self.root / 'task.json'
        task_path.write_text(json.dumps(task_dict), encoding='utf-8')
        with mock.patch('harness.sandbox.preflight'), \
                mock.patch('harness.sandbox.verify_db'), \
                mock.patch('harness.sandbox.openrouter_proxy', return_value=nullcontext(None)), \
                mock.patch('harness.sandbox.snapshot', return_value=None), \
                mock.patch('harness.sandbox.model_run', side_effect=model_side_effect):
            return run_task(
                task_path,
                cli='/usr/bin/true',
                db=self.root / 'db.sqlite',
                state=self.state,
                _quiet=True,
                _return_result=True,
            )

    def test_validate_task_preserves_explicit_read_only_files(self):
        from harness.sandbox import validate_task
        explicit = self.repo / 'explicit.py'
        explicit.write_text('E = 1\n', encoding='utf-8')
        task = validate_task({
            'task_id': 't_explicit',
            'directory': str(self.repo),
            'files': [str(self.test_file)],
            'read_only_files': [str(explicit)],
            'test_argv': ['/usr/bin/true'],
            'mode': 'model',
            'prompt': 'edit test',
        })
        self.assertEqual(task['explicit_read_only_files'], [str(explicit)])
        self.assertIn(str(self.mod_file), task['read_only_files'])
        self.assertIn(str(explicit), task['read_only_files'])

    def test_active_pending_sibling_editable_file_excluded_from_auto_inferred_ro(self):
        import json
        from pathlib import Path
        self._write_sibling_run(
            'sib_pending',
            task_id='t_sib',
            status='pending',
            files=[self.mod_file],
        )

        def fake_model(cli, db, task, run_dir, result, budget, **kwargs):
            Path(task['files'][0]).write_text('def test_ok():\n    assert 1 == 1\n', encoding='utf-8')
            result['cost'] = 0.0
            result['steps'] = 1

        res = self._run_model_task({
            'task_id': 't_main',
            'directory': str(self.repo),
            'files': [str(self.test_file)],
            'test_argv': ['/usr/bin/true'],
            'mode': 'model',
            'prompt': 'edit test',
        }, fake_model)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        recorded_task = json.loads((Path(res['artifact']) / 'task.json').read_text(encoding='utf-8'))
        self.assertNotIn(str(self.mod_file), recorded_task['read_only_files'])

    def test_auto_inferred_ro_modified_by_concurrent_sibling_is_allowed(self):
        import json
        import time
        from pathlib import Path

        def fake_model(cli, db, task, run_dir, result, budget, **kwargs):
            Path(task['files'][0]).write_text('def test_ok():\n    assert 2 == 2\n', encoding='utf-8')
            # Simulate a concurrent sibling run starting mid-run and editing mod.py
            self._write_sibling_run(
                'sib_concurrent',
                task_id='t_sib_concurrent',
                status='pending',
                files=[self.mod_file],
                started_at=time.time(),
            )
            self.mod_file.write_text('VALUE = 2\n', encoding='utf-8')
            result['cost'] = 0.0
            result['steps'] = 1

        res = self._run_model_task({
            'task_id': 't_main_concurrent',
            'directory': str(self.repo),
            'files': [str(self.test_file)],
            'test_argv': ['/usr/bin/true'],
            'mode': 'model',
            'prompt': 'edit test',
        }, fake_model)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        self.assertEqual(self.mod_file.read_text(encoding='utf-8'), 'VALUE = 2\n')
        events_path = Path(res['artifact']) / 'events.jsonl'
        events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        self.assertTrue(
            any(ev.get('event') == 'concurrent_sibling_read_only_change_ignored'
                and ev.get('file') == str(self.mod_file) for ev in events),
            f'expected concurrent_sibling_read_only_change_ignored in {events}',
        )

    def test_explicit_ro_modified_during_run_still_blocked(self):
        import time
        from pathlib import Path

        def fake_model(cli, db, task, run_dir, result, budget, **kwargs):
            Path(task['files'][0]).write_text('def test_ok():\n    assert 3 == 3\n', encoding='utf-8')
            self._write_sibling_run(
                'sib_concurrent_explicit',
                task_id='t_sib_explicit',
                status='pending',
                files=[self.mod_file],
                started_at=time.time(),
            )
            self.mod_file.write_text('VALUE = 3\n', encoding='utf-8')
            result['cost'] = 0.0
            result['steps'] = 1

        res = self._run_model_task({
            'task_id': 't_main_explicit',
            'directory': str(self.repo),
            'files': [str(self.test_file)],
            'read_only_files': [str(self.mod_file)],
            'test_argv': ['/usr/bin/true'],
            'mode': 'model',
            'prompt': 'edit test',
        }, fake_model)
        self.assertEqual(res['status'], 'blocked')
        self.assertEqual(res['reason'], 'read_only_file_modified')

    def test_read_only_public_skeletons_for_test_file_task(self):
        import ast
        from harness.guards import build_read_only_public_skeletons

        filler = "\n".join(f"# filler line {i}" for i in range(150))
        self.mod_file.write_text(
            'from dataclasses import dataclass\n\n'
            'class RefModel:\n'
            '    name: str\n'
            '    value: int\n'
            '    _private: str\n\n'
            '    def __init__(self, name: str, value: int) -> None:\n'
            '        self.name = name\n\n'
            '    def public_method(self, x: int = 0) -> int:\n'
            '        return x\n\n'
            '    def _helper(self) -> None:\n'
            '        return None\n\n\n'
            'async def public_async(s: str) -> str:\n'
            '    return s\n\n'
            'def public_fn(a, b="x"):\n'
            '    return a\n\n'
            'def _private_fn(a):\n'
            '    return a\n\n'
            + filler + '\n',
            encoding='utf-8',
        )

        skeleton = build_read_only_public_skeletons([str(self.mod_file)])
        self.assertTrue(skeleton.startswith('[READ-ONLY PUBLIC SIGNATURES]'))
        self.assertIn(f'--- {self.mod_file} (', skeleton)
        self.assertIn('class RefModel(', skeleton)
        self.assertIn('    name: str', skeleton)
        self.assertIn('    value: int', skeleton)
        self.assertNotIn('_private: str', skeleton)
        self.assertIn('def __init__(self, name: str, value: int', skeleton)
        self.assertIn('def public_method(self, x: int', skeleton)
        self.assertNotIn('_helper', skeleton)
        self.assertIn('async def public_async(s: str)', skeleton)
        self.assertIn('def public_fn(a, b)', skeleton)
        self.assertNotIn('_private_fn', skeleton)

        prompts = []

        def fake_model(cli, db, task, run_dir, result, budget, **kwargs):
            prompts.append(task['prompt'])
            self.test_file.write_text(
                'def test_ok():\n    assert 1 == 1\n', encoding='utf-8'
            )
            result['cost'] = 0.0
            result['steps'] = 1

        self.test_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.test_file.exists():
            self.test_file.write_text('def test_placeholder(): pass\n', encoding='utf-8')
        res = self._run_model_task({
            'task_id': 't_ro_skeleton',
            'directory': str(self.repo),
            'files': [str(self.test_file)],
            'read_only_files': [str(self.mod_file)],
            'test_argv': ['/usr/bin/true'],
            'mode': 'model',
            'prompt': 'edit test only',
        }, fake_model)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        self.assertEqual(len(prompts), 1)

    def test_build_read_only_public_skeletons_includes_return_annotations(self):
        from harness.guards import build_read_only_public_skeletons

        self.mod_file.write_text(
            'class WidgetSpec:\n'
            '    def names(self) -> list[str]:\n'
            '        return []\n\n'
            'def compute_widget(count: int) -> dict[str, int]:\n'
            '    return {}\n',
            encoding='utf-8',
        )

        skeleton = build_read_only_public_skeletons([str(self.mod_file)])
        self.assertTrue(skeleton.startswith('[READ-ONLY PUBLIC SIGNATURES]'))
        self.assertIn('def compute_widget(count: int) -> dict[str, int]', skeleton)
        self.assertIn('def names(self) -> list[str]', skeleton)

    def test_salvage_micro_repair_succeeds_after_step_limit(self):
        import json
        import sys
        from pathlib import Path
        from harness.sandbox import GuardError

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(task['prompt'])
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
                result['steps'] = 5
                result['cost'] = 0.01
                raise GuardError('step_limit')
            self.mod_file.write_text('VALUE = 2\n', encoding='utf-8')
            result['steps'] = 1
            result['cost'] = 0.005

        res = self._run_model_task({
            'task_id': 'h90-step-limit-pass',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 2)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        self.assertEqual(res['salvaged_from'], 'salvage_repaired_step_limit')
        self.assertTrue(res.get('micro_repair_attempted'))
        self.assertEqual(res['test_return_code'], 0)
        events_path = Path(res['artifact']) / 'events.jsonl'
        events = [json.loads(line)['event'] for line in events_path.read_text(encoding='utf-8').splitlines()]
        self.assertIn('salvage_micro_repair_started', events)

    def test_salvage_micro_repair_preserves_original_reason_on_failure(self):
        import sys
        from harness.sandbox import GuardError

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
                result['steps'] = 2
                result['cost'] = 0.01
                raise GuardError('worker_timeout')
            self.mod_file.write_text('VALUE = 100\n', encoding='utf-8')
            result['steps'] = 1
            result['cost'] = 0.005

        res = self._run_model_task({
            'task_id': 'h90-timeout-fail',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 2)
        self.assertEqual(res['status'], 'blocked')
        self.assertEqual(res['reason'], 'worker_timeout')
        self.assertTrue(res.get('micro_repair_attempted'))

    def test_salvage_micro_repair_skipped_for_non_repairable_or_test_timeout(self):
        import sys
        from unittest import mock
        from harness.sandbox import GuardError

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )

        calls = []

        def fake_model_run_non_repairable(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
            result['steps'] = 2
            result['cost'] = 0.01
            raise GuardError('repeated_tool_error')

        res1 = self._run_model_task({
            'task_id': 'h90-non-repairable',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run_non_repairable)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res1['status'], 'blocked')
        self.assertEqual(res1['reason'], 'repeated_tool_error')
        self.assertFalse(res1.get('micro_repair_attempted', False))

        self.mod_file.write_text('VALUE = 1\n', encoding='utf-8')
        calls.clear()

        def fake_model_run_timeout(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
            result['steps'] = 2
            result['cost'] = 0.01
            raise GuardError('worker_timeout')

        with mock.patch('harness.sandbox.execute', return_value=124):
            res2 = self._run_model_task({
                'task_id': 'h90-test-timeout-124',
                'mode': 'model',
                'directory': str(self.repo),
                'files': [str(self.mod_file)],
                'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
                'max_steps': 4,
                'budget_usd': 0.5,
                'prompt': 'set VALUE=2',
            }, fake_model_run_timeout)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res2['status'], 'blocked')
        self.assertEqual(res2['reason'], 'worker_timeout')
        self.assertFalse(res2.get('micro_repair_attempted', False))

    def test_micro_repair_second_round_fixes_test(self):
        import json
        import sys
        from pathlib import Path

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(task['prompt'])
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 98\n', encoding='utf-8')
            elif len(calls) == 2:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
            else:
                self.mod_file.write_text('VALUE = 2\n', encoding='utf-8')
            result['steps'] = 1
            result['cost'] = 0.01

        res = self._run_model_task({
            'task_id': 'h90-two-rounds',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 3)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        self.assertEqual(res.get('micro_repair_rounds'), 2)
        self.assertTrue(res.get('micro_repair_attempted'))
        self.assertEqual(res['test_return_code'], 0)
        events = [json.loads(line) for line
                  in (Path(res['artifact']) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        rounds = [ev.get('round') for ev in events if ev.get('event') == 'micro_repair_started']
        self.assertEqual(rounds, [1, 2])
        self.assertTrue((Path(res['artifact']) / 'test_after_repair_1.log').is_file())

    def test_micro_repair_multifile_two_rounds_accumulate_repaired_files(self):
        import sys
        from unittest import mock

        mod_a = self.repo / 'mod_a.py'
        mod_b = self.repo / 'mod_b.py'
        self.test_file.write_text(
            'from mod_a import VALUE_A\n'
            'from mod_b import VALUE_B\n'
            'def test_vals():\n'
            '    assert VALUE_A == 2\n'
            '    assert VALUE_B == 300\n',
            encoding='utf-8',
        )
        mod_a.write_text('VALUE_A = 1\n', encoding='utf-8')
        mod_b.write_text('VALUE_B = 1\n', encoding='utf-8')
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(task['prompt'])
            if len(calls) == 1:
                mod_a.write_text('VALUE_A = 999\n', encoding='utf-8')
            elif len(calls) == 2:
                mod_a.write_text('VALUE_A = 2\n', encoding='utf-8')
            else:
                mod_b.write_text('VALUE_B = 300\n', encoding='utf-8')
            result['steps'] = 1
            result['cost'] = 0.01

        with mock.patch('harness.sandbox.record_repair_lesson') as lesson_mock:
            res = self._run_model_task({
                'task_id': 'h90-two-files-two-rounds',
                'mode': 'model',
                'directory': str(self.repo),
                'files': [str(mod_a), str(mod_b)],
                'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
                'max_steps': 4,
                'budget_usd': 0.5,
                'prompt': 'fix VALUE_A and VALUE_B',
            }, fake_model_run)

        self.assertEqual(len(calls), 3)
        self.assertEqual(res['status'], 'validation_passed_review_required')
        self.assertEqual(res.get('micro_repair_rounds'), 2)
        self.assertEqual(res['test_return_code'], 0)
        self.assertEqual(mod_a.read_text(encoding='utf-8'), 'VALUE_A = 2\n')
        self.assertEqual(mod_b.read_text(encoding='utf-8'), 'VALUE_B = 300\n')
        lesson_mock.assert_called_once()
        self.assertEqual(lesson_mock.call_args[0][3], [str(mod_a), str(mod_b)])

    def test_micro_repair_no_change_stops_after_round_1(self):
        import json
        import sys
        from pathlib import Path

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
            result['steps'] = 1
            result['cost'] = 0.01

        res = self._run_model_task({
            'task_id': 'h90-no-change',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 2)
        self.assertEqual(res['status'], 'blocked')
        self.assertEqual(res.get('micro_repair_rounds'), 1)
        events = [json.loads(line) for line
                  in (Path(res['artifact']) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('micro_repair_no_change', [ev.get('event') for ev in events])

    def test_micro_repair_timeout_preserves_primary_validation_failed(self):
        import json
        import sys
        from pathlib import Path
        from harness.finops import GuardError

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
                result['steps'] = 1
                result['cost'] = 0.01
                return
            raise GuardError('worker_timeout')

        res = self._run_model_task({
            'task_id': 'h90-repair-timeout-preserves-validation',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 2)
        self.assertEqual(res['status'], 'blocked')
        self.assertEqual(res['reason'], 'validation_failed')
        events = [json.loads(line) for line
                  in (Path(res['artifact']) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('micro_repair_aborted', [ev.get('event') for ev in events])

    def test_micro_repair_spend_threshold_blocks_round_2(self):
        import sys

        self.test_file.write_text(
            'from mod import VALUE\n'
            'def test_val():\n'
            '    assert VALUE == 2\n',
            encoding='utf-8',
        )
        calls = []

        def fake_model_run(cli, db, task, run_dir, result, budget, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                self.mod_file.write_text('VALUE = 99\n', encoding='utf-8')
                result['cost'] = 0.01
            else:
                self.mod_file.write_text('VALUE = 98\n', encoding='utf-8')
                result['cost'] = 0.09
            result['steps'] = 1

        res = self._run_model_task({
            'task_id': 'h90-spend-cap',
            'mode': 'model',
            'directory': str(self.repo),
            'files': [str(self.mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', str(self.test_file)],
            'max_steps': 4,
            'budget_usd': 0.5,
            'prompt': 'set VALUE=2',
        }, fake_model_run)

        self.assertEqual(len(calls), 2)
        self.assertEqual(res['status'], 'blocked')
        self.assertEqual(res.get('micro_repair_rounds'), 1)


class TestEnvAndPreflightTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.repo = Path(os.path.realpath(self._td.name))

    def test_build_test_env_overrides_enriches_pythonpath_and_preserves_caller_first(self):
        from harness.sandbox import build_test_env_overrides

        ai_mcp = self.repo / 'ai' / 'mcp'
        ai_tools = self.repo / 'ai' / 'tools'
        ai_mcp.mkdir(parents=True)
        ai_tools.mkdir(parents=True)
        (ai_tools / 'agent_coding_policy.py').write_text('POLICY = 1\n', encoding='utf-8')
        test_file = ai_tools / 'test_capri_coding_config.py'
        test_file.write_text('import agent_coding_policy\n', encoding='utf-8')

        caller_dir = str(self.repo / 'custom_caller')
        saved = os.environ.get('PYTHONPATH')
        try:
            os.environ['PYTHONPATH'] = caller_dir
            env = build_test_env_overrides({
                'directory': str(self.repo),
                'files': [str(test_file)],
                'test_argv': ['/usr/bin/env', f'PYTHONPATH={caller_dir}', 'python', '-m', 'pytest', str(test_file)],
            })
        finally:
            if saved is None:
                os.environ.pop('PYTHONPATH', None)
            else:
                os.environ['PYTHONPATH'] = saved

        parts = env['PYTHONPATH'].split(os.pathsep)
        self.assertEqual(parts[0], caller_dir)
        self.assertEqual(parts.count(caller_dir), 1)
        self.assertIn(str(self.repo), parts)
        self.assertIn(str(ai_tools), parts)
        self.assertIn(str(ai_mcp), parts)

    def test_build_test_env_overrides_with_run_dir_sets_sandbox_tmp_env(self):
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_test_env_overrides, cleanup_isolation_sandbox, stage_isolation_sandbox

        target = self.repo / 'mod.py'
        target.write_text('VALUE = 1\n', encoding='utf-8')
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        run_dir = Path(os.path.realpath(td.name))

        sb_env = stage_isolation_sandbox(run_dir)
        self.addCleanup(cleanup_isolation_sandbox, run_dir)
        sb_tmp = Path(sb_env['TMPDIR'])

        env = build_test_env_overrides(
            {'directory': str(self.repo), 'files': [str(target)], 'test_argv': ['/usr/bin/true']},
            run_dir=run_dir)
        self.assertEqual(env['TMPDIR'], str(sb_tmp))
        self.assertEqual(env['TEMP'], str(sb_tmp))
        self.assertEqual(env['TMP'], str(sb_tmp))
        self.assertEqual(env['DBT_LOG_PATH'], str(sb_tmp / 'dbt_logs'))
        self.assertEqual(env['DBT_TARGET_PATH'], str(sb_tmp / 'dbt_target'))
        self.assertTrue((sb_tmp / 'pytest_cache').is_dir())
        self.assertNotIn('PYTEST_ADDOPTS', env)

    def test_build_test_env_overrides_with_run_dir_sets_pytest_cache_dir(self):
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_test_env_overrides, cleanup_isolation_sandbox, stage_isolation_sandbox

        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        run_dir = Path(os.path.realpath(td.name))

        sb_env = stage_isolation_sandbox(run_dir)
        self.addCleanup(cleanup_isolation_sandbox, run_dir)
        sb_tmp = Path(sb_env['TMPDIR'])
        expected = f'-o cache_dir={sb_tmp / "pytest_cache"}'

        # The surrounding harness/CI may export PYTEST_ADDOPTS for its own
        # sandbox cache dir; isolate that so this assertion is hermetic.
        inherited = os.environ.pop('PYTEST_ADDOPTS', None)
        try:
            env = build_test_env_overrides(
                {'directory': str(self.repo),
                 'files': [],
                 'test_argv': ['python', '-m', 'pytest', '-q', str(self.repo / 'test_x.py')]},
                run_dir=run_dir)
        finally:
            if inherited is not None:
                os.environ['PYTEST_ADDOPTS'] = inherited
        self.assertEqual(env.get('PYTEST_ADDOPTS'), expected)

        saved = os.environ.get('PYTEST_ADDOPTS')
        try:
            os.environ['PYTEST_ADDOPTS'] = '-o cache_dir=/caller/own'
            preserved = build_test_env_overrides(
                {'directory': str(self.repo),
                 'files': [],
                 'test_argv': ['python', '-m', 'pytest']},
                run_dir=run_dir)
            self.assertNotIn('PYTEST_ADDOPTS', preserved)
        finally:
            if saved is None:
                os.environ.pop('PYTEST_ADDOPTS', None)
            else:
                os.environ['PYTEST_ADDOPTS'] = saved

    def test_preflight_test_argv_rejects_unsupported_flag_unless_script_editable(self):
        import sys
        from harness.sandbox import GuardError, preflight_test_argv

        validator = self.repo / 'validate_openspec.py'
        validator.write_text(
            'import argparse\n'
            'p = argparse.ArgumentParser()\n'
            'p.add_argument("--strict", action="store_true")\n'
            'p.parse_args()\n',
            encoding='utf-8',
        )

        # Non-editable validator with unsupported --change flag -> GuardError
        with self.assertRaises(GuardError) as ctx:
            preflight_test_argv({
                'directory': str(self.repo),
                'files': [str(self.repo / 'other.py')],
                'test_argv': [sys.executable, str(validator), '--change', 'abc'],
            }, self.repo)
        self.assertEqual(str(ctx.exception), 'invalid_test_argv_flags')

        # Supported flag -> no error
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(self.repo / 'other.py')],
            'test_argv': [sys.executable, str(validator), '--strict'],
        }, self.repo)

        # Editable validator -> no error even with unsupported --change flag
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(validator)],
            'test_argv': [sys.executable, str(validator), '--change', 'abc'],
        }, self.repo)

    def test_preflight_test_argv_pytest_missing_target_and_empty_collection(self):
        import sys
        from harness.sandbox import GuardError, preflight_test_argv

        mod_file = self.repo / 'mod.py'
        mod_file.write_text('VALUE = 1\n', encoding='utf-8')
        (self.repo / 'tests').mkdir(exist_ok=True)
        (self.repo / 'tests' / 'test_mod.py').write_text('def test_ok():\n    assert True\n', encoding='utf-8')

        # Missing non-editable pytest target -> missing_test_target
        with self.assertRaises(GuardError) as ctx:
            preflight_test_argv({
                'directory': str(self.repo),
                'files': [str(mod_file)],
                'test_argv': [sys.executable, '-m', 'pytest', 'tests/missing_test.py::test_x'],
            }, self.repo)
        self.assertEqual(str(ctx.exception), 'missing_test_target')

        # Missing target that IS in editable files -> allowed (worker may create it)
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(self.repo / 'tests' / 'new_test.py')],
            'test_argv': [sys.executable, '-m', 'pytest', 'tests/new_test.py'],
        }, self.repo)

        # Existing test file with -k filter matching nothing -> empty_pytest_collection
        with self.assertRaises(GuardError) as ctx:
            preflight_test_argv({
                'directory': str(self.repo),
                'files': [str(mod_file)],
                'test_argv': [sys.executable, '-m', 'pytest', 'tests/test_mod.py', '-k', 'no_such_test_xyz'],
            }, self.repo)
        self.assertEqual(str(ctx.exception), 'empty_pytest_collection')

        # Existing test file with valid collection -> no error
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(mod_file)],
            'test_argv': [sys.executable, '-m', 'pytest', 'tests/test_mod.py'],
        }, self.repo)

    def test_preflight_test_argv_script_missing_positional_args(self):
        import sys
        from harness.sandbox import GuardError, preflight_test_argv

        mod_file = self.repo / 'mod.py'
        mod_file.write_text('VALUE = 1\n', encoding='utf-8')
        req_script = self.repo / 'check_req.py'
        req_script.write_text(
            'import argparse\n'
            'p = argparse.ArgumentParser()\n'
            'p.add_argument("--strict", action="store_true")\n'
            'p.add_argument("target")\n'
            'p.parse_args()\n',
            encoding='utf-8',
        )

        # Zero args when positional target is required -> missing_test_script_args
        with self.assertRaises(GuardError) as ctx:
            preflight_test_argv({
                'directory': str(self.repo),
                'files': [str(mod_file)],
                'test_argv': [sys.executable, str(req_script)],
            }, self.repo)
        self.assertEqual(str(ctx.exception), 'missing_test_script_args')

        # Flag only, still missing positional -> missing_test_script_args
        with self.assertRaises(GuardError) as ctx:
            preflight_test_argv({
                'directory': str(self.repo),
                'files': [str(mod_file)],
                'test_argv': [sys.executable, str(req_script), '--strict'],
            }, self.repo)
        self.assertEqual(str(ctx.exception), 'missing_test_script_args')

        # Positional arg supplied -> no error
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(mod_file)],
            'test_argv': [sys.executable, str(req_script), 'foo.txt'],
        }, self.repo)

        # Optional positional arg -> no error with zero args
        opt_script = self.repo / 'check_opt.py'
        opt_script.write_text(
            'import argparse\n'
            'p = argparse.ArgumentParser()\n'
            'p.add_argument("target", nargs="?")\n'
            'p.parse_args()\n',
            encoding='utf-8',
        )
        preflight_test_argv({
            'directory': str(self.repo),
            'files': [str(mod_file)],
            'test_argv': [sys.executable, str(opt_script)],
        }, self.repo)

    def test_check_yaml_and_jinja_integrity(self):
        from harness.guards import check_yaml_and_jinja_integrity

        # Valid dbt schema.yml with Jinja, block scalar, apostrophe, and list items
        valid_dbt = (
            "version: 2\n"
            "models:\n"
            "  - name: users\n"
            "    description: |\n"
            "      User table it's great\n"
            "      \ttab_inside_block_scalar_is_ok\n"
            "    columns:\n"
            "      - name: id\n"
            "        description: \"{{ doc('user_id') }}\"\n"
            "      - name: email\n"
            "        description: User's email\n"
            "        meta: {a: {b: 1}}\n"
        )
        self.assertEqual(check_yaml_and_jinja_integrity(valid_dbt, "schema.yml"), [])

        # Tab indentation outside block scalar
        tab_yaml = "models:\n\t- name: users\n"
        issues = check_yaml_and_jinja_integrity(tab_yaml, "schema.yml")
        self.assertTrue(any("tab indentation" in i for i in issues), issues)

        # Duplicate sibling mapping keys in same parent / list item
        dup_yaml = (
            "models:\n"
            "  - name: users\n"
            "    description: first\n"
            "    description: second\n"
        )
        issues = check_yaml_and_jinja_integrity(dup_yaml, "schema.yml")
        self.assertTrue(any("duplicate YAML mapping key 'description'" in i for i in issues), issues)

        # Unbalanced quote on single-line scalar
        quote_yaml = 'name: "unclosed\n'
        issues = check_yaml_and_jinja_integrity(quote_yaml, "config.yaml")
        self.assertTrue(any("unbalanced" in i for i in issues), issues)

        # Unclosed Jinja delimiters in .sql and .yml
        sql_bad = "SELECT * FROM {{ ref('users')\n{% if is_incremental()\n"
        issues = check_yaml_and_jinja_integrity(sql_bad, "model.sql")
        self.assertEqual(len(issues), 2, issues)
        self.assertTrue(any("'{{" in i for i in issues), issues)
        self.assertTrue(any("'{%" in i for i in issues), issues)

    def test_check_python_class_and_call_integrity(self):
        from harness.guards import check_python_class_and_call_integrity

        # Wrong positional arity, unknown kwarg, missing self._helper()
        bad_py = (
            "def add(a, b=1):\n"
            "    return a + b\n"
            "\n"
            "class Worker:\n"
            "    def run(self):\n"
            "        self._missing()\n"
            "        return add(1, 2, 3)\n"
            "\n"
            "x = add()\n"
            "y = add(1, bogus=2)\n"
        )
        issues = check_python_class_and_call_integrity(bad_py, "mod.py")
        self.assertTrue(any("has no method '_missing'" in i for i in issues), issues)
        self.assertTrue(any("too many positional arguments" in i for i in issues), issues)
        self.assertTrue(any("missing required argument(s) a" in i for i in issues), issues)
        self.assertTrue(any("unexpected keyword argument 'bogus'" in i for i in issues), issues)

        # Decorated, *args/**kwargs, inherited, __getattr__, and self.attr callable -> no false positives
        clean_py = (
            "def dec(f):\n"
            "    return f\n"
            "\n"
            "@dec\n"
            "def wrapped(a):\n"
            "    return a\n"
            "\n"
            "def variadic(*args, **kwargs):\n"
            "    return args\n"
            "\n"
            "class Child(Base):\n"
            "    def run(self):\n"
            "        return self.inherited_method()\n"
            "\n"
            "class Dyn:\n"
            "    def __getattr__(self, name):\n"
            "        return lambda: None\n"
            "    def go(self):\n"
            "        return self.anything()\n"
            "\n"
            "class WithCallback:\n"
            "    def __init__(self, fn):\n"
            "        self.fn = fn\n"
            "    def call_it(self):\n"
            "        return self.fn()\n"
            "\n"
            "wrapped(1, 2)\n"
            "variadic(1, 2, x=3)\n"
        )
        self.assertEqual(check_python_class_and_call_integrity(clean_py, "clean.py"), [])

    def test_render_guard_plugin_polyglot_hooks(self):
        from harness.sandbox import render_guard_plugin

        plugin = render_guard_plugin()
        for needle in (
            '"apply_patch"',
            '.mjs',
            '"node", "--check"',
            '.ts',
            'Bun.Transpiler',
            '.yaml',
            '.yml',
            '.sql',
            '[HARNESS IN-LOOP YAML/JINJA CHECK FAILED]',
            'Bun.which("ruff")',
            'has no method',
            'unexpected kwarg',
        ):
            self.assertIn(needle, plugin)


class PolyglotCompanionAndSymbolContextTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.task_dir = os.path.realpath(self._td.name)

    def _write(self, rel_path, content=''):
        path = os.path.join(self.task_dir, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(content)
        return path

    def test_2hop_python_chain_ranks_models_and_skips_sensitive(self):
        service = self._write('service.py', 'from repo import load_user\n')
        repo = self._write('repo.py', 'from models import UserRecord\n\ndef load_user():\n    return UserRecord\n')
        models = self._write(
            'models.py',
            'from dataclasses import dataclass\n\n@dataclass\nclass UserRecord:\n    user_id: int\n',
        )
        secret_env = self._write('.env', 'SECRET=1\n')
        result = infer_read_only_companion_files(
            [service],
            directory=self.task_dir,
            prompt='Update `service.py` to handle `UserRecord` fields',
        )
        self.assertIn(repo, result)
        self.assertIn(models, result)
        self.assertNotIn(secret_env, result)

        from harness.guards import build_cross_file_symbol_context
        ctx = build_cross_file_symbol_context(
            [service],
            prompt='Handle `UserRecord` in `service.py`',
            directory=self.task_dir,
        )
        self.assertIn('class UserRecord:', ctx)
        self.assertIn('user_id: int', ctx)

    def test_mjs_relative_import_companion_and_symbol_context(self):
        main_mjs = self._write(
            'src/main.mjs',
            "import { computeBounds } from './bounds.mjs';\nexport function run() { return computeBounds(); }\n",
        )
        bounds_mjs = self._write(
            'src/bounds.mjs',
            'export function computeBounds(width, height) {\n  return width * height;\n}\n'
            'export const MAX_BOUNDS = 100;\n',
        )
        result = infer_read_only_companion_files([main_mjs], directory=self.task_dir)
        self.assertEqual(result, [bounds_mjs])

        from harness.guards import build_cross_file_symbol_context
        ctx = build_cross_file_symbol_context(
            [main_mjs],
            prompt='Fix `computeBounds` usage',
            directory=self.task_dir,
        )
        self.assertIn('src/bounds.mjs', ctx)
        self.assertIn('export function computeBounds(width, height)', ctx)

    def test_dbt_ref_companion_discovery_under_models(self):
        fct_sql = self._write(
            'models/marts/fct_orders.sql',
            "select * from {{ ref('stg_payments') }}\n",
        )
        stg_sql = self._write(
            'models/staging/stg_payments.sql',
            'select 1 as payment_id\n',
        )
        stg_yml = self._write(
            'models/staging/schema.yml',
            'version: 2\nmodels:\n  - name: stg_payments\n',
        )
        result = infer_read_only_companion_files([fct_sql], directory=self.task_dir)
        self.assertIn(stg_sql, result)
        self.assertIn(stg_yml, result)

    def test_nonexistent_test_file_infers_subpackage_target_and_2hop_contract(self):
        handler = self._write(
            'pkg/sub/handler.py',
            'from contracts import HandlerSchema\n\ndef run():\n    return HandlerSchema\n',
        )
        contracts = self._write(
            'pkg/contracts.py',
            'class HandlerSchema:\n    pass\n',
        )
        # The editable test file does not exist yet (brand-new task).
        missing_test = os.path.join(self.task_dir, 'pkg', 'tests', 'test_handler.py')
        result = infer_read_only_companion_files([missing_test], directory=self.task_dir)
        self.assertIn(handler, result)
        self.assertIn(contracts, result)


class RuntimeAssertionLocalsTests(unittest.TestCase):
    def test_extract_runtime_assertion_locals_parses_diff_strips_noise_redacts_and_bounds(self):
        from harness.guards import extract_runtime_assertion_locals

        long_str = 'x' * 300
        diag_log = (
            "=================================== FAILURES ===================================\n"
            "________________________________ test_dict_diff ________________________________\n"
            "tests/test_ex.py:4: in test_dict_diff\n"
            "    compute(actual)\n"
            "outer_only = 999\n"
            "src/mod.py:12: in compute\n"
            "    assert actual == expected\n"
            "E   AssertionError: assert {'a': 1, 'b': 2} == {'a': 1, 'b': 9}\n"
            "E     Full diff:\n"
            "E     - {'a': 1, 'b': 9}\n"
            "E     + {'a': 1, 'b': 2}\n"
            "actual     = {'a': 1, 'b': 2}\n"
            "expected   = {'a': 1, 'b': 9}\n"
            "__builtins__ = <builtins>\n"
            "mod        = <module 'mod' from '/tmp/mod.py'>\n"
            "helper     = <function helper at 0x104abc120>\n"
            "os_env     = environ({'PATH': '/usr/bin'})\n"
            "cfg        = <AppConfig object at 0x104abc999>\n"
            f"api_key    = '{'sk-or-' + 'v1-secret1234567890abcdef'}'\n"
            f"pem_key    = '{'-----BEGIN RSA ' + 'PRIVATE KEY-----'}\\nMIIEowIBAAKCAQEA123456789012345678901234567890'\n"
            f"long_val   = '{long_str}'\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/test_ex.py::test_dict_diff - AssertionError\n"
        )
        out = extract_runtime_assertion_locals(diag_log)
        self.assertIn("E     - {'a': 1, 'b': 9}", out)
        self.assertIn("actual = {'a': 1, 'b': 2}", out)
        self.assertIn("expected = {'a': 1, 'b': 9}", out)
        self.assertNotIn("outer_only", out)
        self.assertNotIn("__builtins__", out)
        self.assertNotIn("<module", out)
        self.assertNotIn("<function", out)
        self.assertNotIn("environ({", out)
        self.assertNotIn("<AppConfig", out)
        self.assertNotIn("sk-or-" + "v1-secret", out)
        self.assertNotIn("MIIEowIBAAKCAQEA", out)
        self.assertIn("[REDACTED]", out)
        long_lines = [line for line in out.splitlines() if line.startswith("long_val = ")]
        self.assertEqual(len(long_lines), 1)
        self.assertLessEqual(len(long_lines[0]), len("long_val = ") + 240)

        bounded = extract_runtime_assertion_locals(diag_log, max_chars=120)
        self.assertLessEqual(len(bounded), 120)
        self.assertTrue(bounded)

    def test_build_micro_repair_prompt_injects_runtime_assertion_locals(self):
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_micro_repair_prompt

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mod_file = tmp_path / 'mod.py'
            mod_file.write_text('def val():\n    return 1\n', encoding='utf-8')
            run_dir = tmp_path / 'run'
            run_dir.mkdir()
            (run_dir / 'changes.patch').write_text('--- a/mod.py\n+++ b/mod.py\n', encoding='utf-8')
            (run_dir / 'test.log').write_text(
                'FAILED test_mod.py::test_val - AssertionError: assert 1 == 2\n',
                encoding='utf-8',
            )
            (run_dir / 'test_assertion_locals.log').write_text(
                "test_mod.py:3: in test_val\n"
                "    assert actual == expected\n"
                "E   AssertionError: assert {'k': 1} == {'k': 2}\n"
                "actual     = {'k': 1}\n"
                "expected   = {'k': 2}\n",
                encoding='utf-8',
            )
            task = {
                'prompt': 'fix val()',
                'directory': str(tmp_path),
                'files': [str(mod_file)],
                'read_only_files': [],
            }
            prompt = build_micro_repair_prompt(task, run_dir)
            self.assertIn('\n[RUNTIME_ASSERTION_LOCALS]\n', prompt)
            self.assertIn("actual = {'k': 1}", prompt)
            self.assertLess(
                prompt.index('[TEST_ARGV FAILURE'),
                prompt.index('[RUNTIME_ASSERTION_LOCALS]'),
            )

    def test_capture_assertion_locals_strips_quiet_and_swallows_timeout(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        from harness.sandbox import GuardError, _capture_assertion_locals

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / 'test.log').write_text(
                'FAILED tests/test_mod.py::test_a - AssertionError: assert 1 == 2\n'
                'E   AssertionError: assert 1 == 2\n',
                encoding='utf-8',
            )
            recorded = {}

            def fake_execute(argv, directory, timeout, path, *, env_overrides=None):
                recorded['argv'] = argv
                recorded['timeout'] = timeout
                recorded['path'] = path
                raise GuardError('command_timeout')

            task = {
                'directory': tmp,
                'test_argv': [sys.executable, '-m', 'pytest', '-q', str(Path(tmp) / 'tests')],
                'test_timeout_seconds': 60,
            }
            with mock.patch('harness.sandbox.execute', side_effect=fake_execute):
                _capture_assertion_locals(task, run_dir)

            self.assertEqual(recorded['timeout'], 15)
            self.assertEqual(recorded['path'], run_dir / 'test_assertion_locals.log')
            self.assertNotIn('-q', recorded['argv'])
            self.assertIn('--showlocals', recorded['argv'])
            self.assertIn('-vv', recorded['argv'])
            self.assertIn('--tb=short', recorded['argv'])
            self.assertIn('--no-header', recorded['argv'])


from harness.sandbox import is_seatbelt_available


class SeatbeltSandboxTests(unittest.TestCase):
    def test_build_seatbelt_profile_canonicalizes_and_escapes(self):
        import os
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_seatbelt_profile, wrap_argv_with_seatbelt

        with tempfile.TemporaryDirectory() as tmp:
            quoted_dir = Path(tmp) / 'dir"with"quotes'
            quoted_dir.mkdir()
            secret_dir = Path(tmp) / 'secret_creds'
            secret_dir.mkdir()

            profile = build_seatbelt_profile(
                writable_paths=['/tmp', quoted_dir],
                denied_read_paths=[secret_dir],
                allow_localhost_only=True,
                allowed_tcp_ports=[8080],
            )
            self.assertTrue(profile.startswith('(version 1)\n(allow default)\n(deny file-write*)\n'))
            self.assertIn(f'(allow file-write* (subpath "{os.path.realpath("/tmp")}"))', profile)
            self.assertIn('dir\\"with\\"quotes', profile)
            self.assertIn(f'(deny file-read* (subpath "{os.path.realpath(secret_dir)}"))', profile)
            self.assertIn('(allow network* (local unix))', profile)
            self.assertIn('(deny network-outbound (remote ip))', profile)
            self.assertIn('(allow network-outbound (remote ip "localhost:8080"))', profile)

            profile_localhost = build_seatbelt_profile(
                writable_paths=[quoted_dir],
                allow_localhost_only=True,
            )
            self.assertIn('(allow network-outbound (remote ip "localhost:*"))', profile_localhost)

            wrapped = wrap_argv_with_seatbelt(['python3', '-V'], Path(tmp) / 'p.sb')
            self.assertEqual(wrapped, ['/usr/bin/sandbox-exec', '-f', str(Path(tmp) / 'p.sb'), 'python3', '-V'])

    def test_validate_task_os_sandbox_modes(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock
        from harness.proxy import GuardError
        from harness.sandbox import validate_task

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'a.py'
            target.write_text('x = 1\n', encoding='utf-8')
            base = {
                'task_id': 't-sb',
                'directory': tmp,
                'files': [str(target)],
                'prompt': 'edit a.py',
                'test_argv': ['/usr/bin/true'],
            }
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop('HARNESS_OS_SANDBOX', None)
                os.environ.pop('HARNESS_DIFF_CRITIC', None)
                expected_sb = 'test_only' if is_seatbelt_available() else 'off'
                self.assertEqual(validate_task(dict(base))['os_sandbox'], expected_sb)
                self.assertTrue(validate_task(dict(base))['enable_diff_critic'])
            with mock.patch.dict(os.environ, {'HARNESS_OS_SANDBOX': 'off'}):
                self.assertEqual(validate_task(dict(base))['os_sandbox'], 'off')
            with mock.patch.dict(os.environ, {'HARNESS_OS_SANDBOX': 'test_only'}):
                self.assertEqual(validate_task(dict(base))['os_sandbox'], 'test_only')
            with mock.patch.dict(os.environ, {'HARNESS_DIFF_CRITIC': '0'}):
                self.assertFalse(validate_task(dict(base))['enable_diff_critic'])
            with mock.patch.dict(os.environ, {'HARNESS_DIFF_CRITIC': 'true'}):
                self.assertTrue(validate_task(dict(base))['enable_diff_critic'])
            self.assertTrue(validate_task({**base, 'enable_diff_critic': True})['enable_diff_critic'])
            with self.assertRaises(GuardError) as ctx_type:
                validate_task({**base, 'enable_diff_critic': 'yes'})
            self.assertEqual(str(ctx_type.exception), 'invalid_enable_diff_critic_flag')
            for mode in ('off', 'test_only', 'strict'):
                t = validate_task({**base, 'os_sandbox': mode})
                self.assertEqual(t['os_sandbox'], mode)
            with self.assertRaises(GuardError) as ctx:
                validate_task({**base, 'os_sandbox': 'bogus'})
            self.assertEqual(str(ctx.exception), 'invalid_os_sandbox')

    @unittest.skipUnless(is_seatbelt_available(), "macOS sandbox-exec required")
    def test_seatbelt_exec_enforces_write_confinement(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_seatbelt_profile, wrap_argv_with_seatbelt

        with tempfile.TemporaryDirectory() as allowed_tmp, tempfile.TemporaryDirectory() as outside_tmp:
            profile_path = Path(allowed_tmp) / 'test.sb'
            profile_path.write_text(
                build_seatbelt_profile(writable_paths=[allowed_tmp], allow_localhost_only=True),
                encoding='utf-8',
            )
            inside_file = Path(allowed_tmp) / 'ok.txt'
            ok_argv = wrap_argv_with_seatbelt(
                [sys.executable, '-c', f'from pathlib import Path; Path({str(inside_file)!r}).write_text("ok")'],
                profile_path,
            )
            ok_proc = subprocess.run(ok_argv, capture_output=True, text=True)
            if ok_proc.returncode == 71 and 'Operation not permitted' in ok_proc.stderr:
                self.skipTest('nested sandbox-exec denied in this environment')
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            self.assertEqual(inside_file.read_text(encoding='utf-8'), 'ok')

            outside_file = Path(outside_tmp) / 'blocked.txt'
            bad_argv = wrap_argv_with_seatbelt(
                [sys.executable, '-c', f'from pathlib import Path; Path({str(outside_file)!r}).write_text("no")'],
                profile_path,
            )
            bad_proc = subprocess.run(bad_argv, capture_output=True, text=True)
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn('PermissionError', bad_proc.stderr)
            self.assertFalse(outside_file.exists())

    def test_stage_test_seatbelt_profile_includes_enclosing_git_repo_root(self):
        import re
        import tempfile
        from pathlib import Path
        from harness.sandbox import _stage_test_seatbelt_profile

        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp) / 'repo'
            task_dir = repo_root / 'services' / 'worker'
            task_dir.mkdir(parents=True)
            (repo_root / '.git').mkdir()
            run_dir = Path(tmp) / 'run'
            run_dir.mkdir()
            task = {
                'task_id': 'sb-repo-root',
                'directory': str(task_dir),
                'files': [str(task_dir / 'mod.py')],
                'mode': 'model',
            }
            profile_path = _stage_test_seatbelt_profile(task, run_dir)
            profile = profile_path.read_text(encoding='utf-8')
            canon = str(Path(repo_root).resolve())
            self.assertIn('(allow file-write* (regex #"^' + re.escape(canon), profile)

    def test_build_seatbelt_profile_bytecode_cache_roots(self):
        import re
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_seatbelt_profile

        with tempfile.TemporaryDirectory() as tmp:
            repo_tmp = Path(tmp) / 'repo'
            (repo_tmp / 'tests').mkdir(parents=True)
            canon = str(Path(repo_tmp).resolve())
            profile = build_seatbelt_profile(bytecode_cache_roots=[repo_tmp])
            self.assertIn('(allow file-write* (regex #"^' + re.escape(canon), profile)
            self.assertIn('(.+/)?((__pycache__|\\.pytest_cache|\\.hypothesis|\\.ruff_cache|\\.mypy_cache|logs|generated)(/.*)?|pytest-cache-files-[^/]+(/.*)?)', profile)
            empty = build_seatbelt_profile()
            self.assertNotIn('(regex #', empty)

    def test_seatbelt_profile_allows_generated_logs_and_pytest_cache_dirs(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_seatbelt_profile, wrap_argv_with_seatbelt

        with tempfile.TemporaryDirectory() as allowed_tmp, tempfile.TemporaryDirectory() as outside_tmp:
            profile_path = Path(allowed_tmp) / 'test.sb'
            profile = build_seatbelt_profile(
                writable_paths=[allowed_tmp],
                bytecode_cache_roots=[allowed_tmp],
                allow_localhost_only=True,
            )
            for marker in ('\\.mypy_cache', '|logs', '|generated', 'pytest-cache-files-'):
                self.assertIn(marker, profile)
            profile_path.write_text(profile, encoding='utf-8')

            writes = {
                'logs/dbt.log': 'log',
                'generated/out.txt': 'gen',
                '.mypy_cache/x': 'my',
                'pytest-cache-files-abc/tmp': 'pf',
            }
            script = (
                'from pathlib import Path\n'
                + ''.join(
                    f'Path({str(Path(allowed_tmp) / rel)!r}).parent.mkdir(parents=True, exist_ok=True);'
                    f'Path({str(Path(allowed_tmp) / rel)!r}).write_text({content!r})\n'
                    for rel, content in writes.items())
            )
            import shutil
            if not shutil.which('sandbox-exec'):
                self.skipTest('macOS sandbox-exec not available')
            ok_argv = wrap_argv_with_seatbelt([sys.executable, '-c', script], profile_path)
            ok_proc = subprocess.run(ok_argv, capture_output=True, text=True)
            if ok_proc.returncode == 71 and 'Operation not permitted' in ok_proc.stderr:
                self.skipTest('nested sandbox-exec denied in this environment')
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            for rel, content in writes.items():
                self.assertEqual((Path(allowed_tmp) / rel).read_text(encoding='utf-8'), content)

            outside_file = Path(outside_tmp) / 'blocked.py'
            bad_argv = wrap_argv_with_seatbelt(
                [sys.executable, '-c', f'from pathlib import Path; Path({str(outside_file)!r}).write_text("no")'],
                profile_path,
            )
            bad_proc = subprocess.run(bad_argv, capture_output=True, text=True)
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn('PermissionError', bad_proc.stderr)
            self.assertFalse(outside_file.exists())

    @unittest.skipUnless(is_seatbelt_available(), "macOS sandbox-exec required")
    def test_seatbelt_exec_bytecode_cache_allowed_source_blocked(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_seatbelt_profile, wrap_argv_with_seatbelt

        with tempfile.TemporaryDirectory() as tmp:
            repo_tmp = Path(tmp) / 'repo'
            tests_dir = repo_tmp / 'tests'
            tests_dir.mkdir(parents=True)
            profile_path = Path(tmp) / 'test.sb'
            profile_path.write_text(
                build_seatbelt_profile(bytecode_cache_roots=[repo_tmp], allow_localhost_only=True),
                encoding='utf-8',
            )
            pyc_path = tests_dir / '__pycache__' / 'x.pyc'
            ok_argv = wrap_argv_with_seatbelt(
                [sys.executable, '-c',
                 f'from pathlib import Path; p = Path({str(pyc_path)!r}); p.parent.mkdir(exist_ok=True); p.write_bytes(b"pyc")'],
                profile_path,
            )
            ok_proc = subprocess.run(ok_argv, capture_output=True, text=True)
            if ok_proc.returncode == 71 and 'Operation not permitted' in ok_proc.stderr:
                self.skipTest('nested sandbox-exec denied in this environment')
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            self.assertEqual(pyc_path.read_bytes(), b'pyc')

            src_path = tests_dir / 'test_x.py'
            bad_argv = wrap_argv_with_seatbelt(
                [sys.executable, '-c', f'from pathlib import Path; Path({str(src_path)!r}).write_text("no")'],
                profile_path,
            )
            bad_proc = subprocess.run(bad_argv, capture_output=True, text=True)
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertFalse(src_path.exists())

    def test_run_semantic_diff_critic_auth_bearer_and_openrouter_prefix(self):
        import json as _json
        import os
        from unittest import mock
        from harness.sandbox import run_semantic_diff_critic

        task = {'model': 'openrouter/z-ai/glm-5.3-flash', 'prompt': 'edit'}
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured['url'] = req.full_url
            captured['auth'] = req.headers.get('Authorization')
            captured['model'] = _json.loads(req.data.decode('utf-8'))['model']
            body = _json.dumps(
                {'choices': [{'message': {'content': '{"verdict": "pass", "issues": []}'}}]}
            ).encode('utf-8')
            return mock.MagicMock(**{'__enter__.return_value.read.return_value': body})

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('OPENROUTER_API_KEY', None)
            with mock.patch('harness.sandbox.urllib.request.urlopen', side_effect=fake_urlopen):
                out = run_semantic_diff_critic(
                    task, '- a\n+ b\n',
                    base_url='https://openrouter.ai/api/v1/chat/completions',
                    auth_bearer='test-bearer-token',
                )
        self.assertEqual(out['verdict'], 'pass')
        self.assertEqual(captured['auth'], 'Bearer test-bearer-token')
        self.assertEqual(captured['model'], 'z-ai/glm-5.3-flash')
        self.assertIn('openrouter.ai', captured['url'])

    def test_run_semantic_diff_critic_skips_openrouter_without_key(self):
        import os
        from unittest import mock
        from harness.sandbox import run_semantic_diff_critic

        task = {'model': 'openrouter/z-ai/glm-5.3-flash', 'prompt': 'edit'}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('OPENROUTER_API_KEY', None)
            with mock.patch('harness.sandbox.urllib.request.urlopen') as urlopen_mock:
                out = run_semantic_diff_critic(
                    task, '- a\n+ b\n', base_url='https://openrouter.ai/api/v1/chat/completions'
                )
        self.assertEqual(out, {'verdict': 'pass', 'issues': [], 'skipped': True})
        urlopen_mock.assert_not_called()

    def test_render_guard_plugin_includes_heartbeat_recorder(self):
        import tempfile
        from pathlib import Path
        from harness.sandbox import render_guard_plugin, stage_guard_plugin

        with tempfile.TemporaryDirectory() as td:
            hb = Path(td) / 'hb.json'
            text = render_guard_plugin(heartbeat_path=hb)
            self.assertIn('recordGuardHeartbeat', text)
            self.assertIn(str(hb.resolve()), text)
            run_dir = Path(td) / 'run'
            plugin = stage_guard_plugin(run_dir)
            self.assertIn('guard_heartbeat.json', plugin.read_text())

    def test_check_guard_plugin_heartbeat_warns_when_inactive(self):
        import json
        import tempfile
        from pathlib import Path
        from harness.sandbox import check_guard_plugin_heartbeat

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            hb_path = run_dir / '.opencode' / 'guard_heartbeat.json'

            missing = check_guard_plugin_heartbeat(run_dir, files_changed=True, check_enabled=True)
            self.assertTrue(missing['inactive_warning'])

            hb_path.parent.mkdir(parents=True)
            hb_path.write_text(json.dumps({'loaded': True, 'setup_calls': 1,
                                           'hook_calls': 1, 'write_hook_calls': 0}))
            zero = check_guard_plugin_heartbeat(run_dir, files_changed=True, check_enabled=True)
            self.assertTrue(zero['inactive_warning'])

            hb_path.write_text(json.dumps({'loaded': True, 'setup_calls': 1,
                                           'hook_calls': 2, 'write_hook_calls': 1}))
            active = check_guard_plugin_heartbeat(run_dir, files_changed=True, check_enabled=True)
            self.assertFalse(active['inactive_warning'])

            disabled = check_guard_plugin_heartbeat(run_dir, files_changed=True, check_enabled=False)
            self.assertFalse(disabled['inactive_warning'])

    def test_ensure_opencode_canary_uses_cache_until_fingerprint_changes(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from harness.sandbox import _guard_plugin_template_hash, ensure_opencode_canary

        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / 'state'
            state.mkdir()
            cli = Path(td) / 'dummy_cli.py'
            cli.write_text('#!/usr/bin/env python\n')
            cache_path = state / 'opencode_canary.json'
            cached = {'ok': True, 'cli_mtime_ns': cli.stat().st_mtime_ns,
                      'plugin_hash': _guard_plugin_template_hash()}
            cache_path.write_text(json.dumps(cached))

            fresh = {'ok': True, 'reason': '', 'plugin_hash': 'fresh'}
            with mock.patch('harness.sandbox.run_opencode_canary', return_value=fresh) as runner:
                res = ensure_opencode_canary(cli=str(cli), state=state)
            runner.assert_not_called()
            self.assertTrue(res.get('ok'))

            changed = dict(cached, plugin_hash='stale-hash')
            cache_path.write_text(json.dumps(changed))
            with mock.patch('harness.sandbox.run_opencode_canary', return_value=fresh) as runner:
                res = ensure_opencode_canary(cli=str(cli), state=state)
            runner.assert_called_once()
            self.assertEqual(res, fresh)

    def test_cli_canary_subcommand_exit_codes(self):
        import tempfile
        from unittest import mock
        from harness.cli import main

        with tempfile.TemporaryDirectory() as td:
            with mock.patch('harness.sandbox.run_opencode_canary',
                            return_value={'ok': True, 'plugin_hash': 'h'}):
                self.assertEqual(main(['canary', '--state-dir', td, '--json']), 0)
            with mock.patch('harness.sandbox.run_opencode_canary',
                            return_value={'ok': False, 'reason': 'guard_plugin_inactive'}):
                self.assertEqual(main(['canary', '--state-dir', td, '--json']), 1)

    def test_config_for_disables_builtin_patch_tools(self):
        import tempfile
        task = make_task(tempfile.mkdtemp(), [__file__])
        cfg = config_for(task)
        self.assertEqual(cfg['tools'], {'patch': False, 'apply_patch': False})
        perms = cfg['agents']['guarded_worker']['permissions']
        actions = {p['action'] for p in perms}
        self.assertNotIn('patch', actions)
        self.assertNotIn('apply_patch', actions)
        self.assertIn('edit', actions)
        self.assertIn('harness_apply_patch', actions)

    def test_should_use_smart_tier_explicit_only_and_repair_prompt_scope(self):
        import tempfile
        from pathlib import Path
        from harness.sandbox import build_micro_repair_prompt, should_use_smart_tier

        root = tempfile.mkdtemp()
        f1 = os.path.join(root, 'a.py')
        f2 = os.path.join(root, 'b.py')
        for p in (f1, f2):
            with open(p, 'w') as fh:
                fh.write('x = 1\n')
        base = {'task_id': 't2', 'directory': root, 'files': [f1, f2],
                'mode': 'model', 'max_steps': 16, 'prompt': 'do work'}
        self.assertFalse(should_use_smart_tier(base, [f1, f2]))
        self.assertTrue(should_use_smart_tier(dict(base, tier='smart'), [f1, f2]))
        self.assertTrue(should_use_smart_tier(dict(base, complexity='high'), [f1, f2]))

        repair_task = dict(base, files=[f1], read_only_files=[f2])
        rd = Path(tempfile.mkdtemp())
        originals = {f1: b'x = 0\n'}
        prompt = build_micro_repair_prompt(repair_task, rd, originals)
        self.assertIn('Allowed editable files (use exact absolute paths ONLY', prompt)
        self.assertIn(f1, prompt)

    def test_check_salvage_completeness_early_edit_before_mid_action_text_still_rejects(self):
        import json as _json
        import tempfile
        from pathlib import Path
        from harness.sandbox import _check_salvage_completeness

        rd = Path(tempfile.mkdtemp())
        work_dir = Path(tempfile.mkdtemp())
        f1 = str(work_dir / 'mod.py')
        f2 = str(work_dir / 'other.py')
        Path(f1).write_text('a = 1\n', encoding='utf-8')
        Path(f2).write_text('x = 1\n', encoding='utf-8')

        def _write_log(lines):
            (rd / 'worker.log').write_text(
                '\n'.join(_json.dumps(entry) for entry in lines) + '\n',
                encoding='utf-8')

        edit_call = {'type': 'tool_use',
                     'part': {'type': 'tool', 'tool': 'edit', 'status': 'completed'}}
        mid_action_text = {'type': 'text',
                           'part': {'type': 'text', 'text': "Now I'll also edit:"}}

        # Completed edit BEFORE the mid-action text: run was interrupted after
        # the edit, so salvage must still be rejected.
        _write_log([edit_call, mid_action_text])
        result_early = _check_salvage_completeness(
            {'files': [f1]}, rd, {f1: 'a'}, {f1: 'b'},
            semantic_critic_passed=False)
        self.assertIn(result_early, (None, 'salvage_interrupted_mid_action'))

        # Completed edit AFTER the mid-action text: the announced follow-up
        # edit did happen, so salvage is complete.
        _write_log([mid_action_text, edit_call])
        self.assertIsNone(
            _check_salvage_completeness({'files': [f1]}, rd, {f1: 'a'}, {f1: 'b'},
                                        semantic_critic_passed=False))

        # Semantic critic passed with 2 non-test files, only 1 modified.
        _write_log([mid_action_text, edit_call])
        self.assertIsNone(
            _check_salvage_completeness({'files': [f1, f2]}, rd,
                                        {f1: 'a', f2: 'x'}, {f1: 'b', f2: 'x'},
                                        semantic_critic_passed=True))

    def test_proxy_sse_keepalive_stall_triggers_provider_failover(self):
        import http.server
        import json as _json
        import threading
        import time
        import urllib.request
        from unittest import mock

        from harness.proxy import OpenRouterGuardProxy

        class UpstreamHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    length = int(self.headers.get('Content-Length') or 0)
                    payload = _json.loads(self.rfile.read(length).decode('utf-8'))
                except (ValueError, UnicodeDecodeError):
                    payload = {}
                order = payload.get('provider') if isinstance(payload, dict) else None
                first_provider = None
                if isinstance(order, dict):
                    order_list = order.get('order')
                    if isinstance(order_list, list) and order_list:
                        first_provider = order_list[0]
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('X-OpenRouter-Provider',
                                 'z-ai' if first_provider == 'z-ai' else 'novita')
                self.send_header('Connection', 'close')
                self.end_headers()
                if first_provider == 'z-ai':
                    # Attempt 1: keepalive-only SSE stall, never a real token.
                    try:
                        for _ in range(8):
                            self.wfile.write(b': OPENROUTER PROCESSING\n\n')
                            self.wfile.flush()
                            time.sleep(0.1)
                    except OSError:
                        pass
                else:
                    # Attempt 2 (failed-over provider): real stream immediately.
                    self.wfile.write(
                        b'data: {"id":"gen-ok","choices":[{"delta":{"content":"ok"}}]}\n\n')
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()

        upstream = http.server.ThreadingHTTPServer(('127.0.0.1', 0), UpstreamHandler)
        upstream.daemon_threads = True
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        proxy = OpenRouterGuardProxy(
            mock.MagicMock(),
            upstream_url=f'http://127.0.0.1:{upstream.server_address[1]}',
            request_timeout=0.35,
            default_model='openrouter/z-ai/glm-5.3-flash')
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)

        body = _json.dumps({
            'model': 'openrouter/z-ai/glm-5.3-flash',
            'stream': True,
            'messages': [{'role': 'user', 'content': 'hi'}],
        }).encode('utf-8')
        req = urllib.request.Request(
            proxy.base_url + '/chat/completions', data=body,
            headers={'Content-Type': 'application/json',
                     'Authorization': 'Bearer test-key'},
            method='POST')
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            resp_body = resp.read().decode('utf-8')
        self.assertIn('gen-ok', resp_body)


class WorkspaceLessonAuditTests(unittest.TestCase):
    def setUp(self):
        import json as _json
        import tempfile
        from pathlib import Path
        self._json = _json
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        from pathlib import Path as _P
        self.state = _P(self._td.name) / 'state'
        self.state.mkdir(parents=True)
        self.ws = _P(self._td.name) / 'ws'
        self.ws.mkdir()
        self.main_file = self.ws / 'src.py'
        self.main_file.write_text('x = 1\n')

    def _write_lessons(self, recs):
        (self.state / 'lessons.jsonl').write_text(
            ''.join(self._json.dumps(r) + '\n' for r in recs), encoding='utf-8')

    def _lesson(self, **kw):
        from harness.sandbox import resolve_project_identity
        project_id, _ = resolve_project_identity(str(self.ws), ['src.py'])
        rec = {'timestamp': '2026-01-01T00:00:00+00:00', 'task_id': 't',
               'task_dir': str(self.ws), 'project_id': project_id, 'subprojects': [],
               'files': ['src.py'], 'error_signature': 'sig', 'model': 'm'}
        rec.update(kw)
        return rec

    def _read_lessons(self):
        return [self._json.loads(l)
                for l in (self.state / 'lessons.jsonl').read_text().splitlines() if l]

    def test_supersede_on_new_fix_summary(self):
        from harness import sandbox as sandbox_mod
        from harness.sandbox import audit_workspace_lessons, record_repair_lesson
        orig = sandbox_mod._extract_patch_fix_summary
        sandbox_mod._extract_patch_fix_summary = lambda text, max_chars=1200: text
        try:
            first = record_repair_lesson(
                self.state, {'task_id': 't', 'task_dir': str(self.ws), 'model': 'm'},
                'E   ValueError: bad\n', [str(self.main_file)], 'Fix A')
            self.assertTrue(first)
            second = record_repair_lesson(
                self.state, {'task_id': 't2', 'task_dir': str(self.ws), 'model': 'm'},
                'E   ValueError: bad\n', [str(self.main_file)], 'Fix B')
            self.assertTrue(second and second != first)
            recs = self._read_lessons()
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0].get('superseded_by'), second)
            self.assertEqual(recs[1].get('lesson_id'), second)
            # Identical fix_summary is skipped (no third record).
            third = record_repair_lesson(
                self.state, {'task_id': 't3', 'task_dir': str(self.ws), 'model': 'm'},
                'E   ValueError: bad\n', [str(self.main_file)], 'Fix B')
            self.assertIsNone(third)
            self.assertEqual(len(self._read_lessons()), 2)
            audit = audit_workspace_lessons(self.state / 'lessons.jsonl', self.ws)
            self.assertEqual(audit['counts']['superseded'], 1)
            self.assertEqual(audit['counts']['supported'], 1)
        finally:
            sandbox_mod._extract_patch_fix_summary = orig

    def test_audit_absent_apply_and_load_filtering(self):
        from harness.sandbox import (audit_workspace_lessons,
                                     load_workspace_lessons)
        recs = [self._lesson(files=['gone.py'], error_signature='sig1'),
                self._lesson(files=['src.py'], error_signature='sig2'),
                self._lesson(error_signature='sig3', inactive=True),
                self._lesson(error_signature='sig4', superseded_by='x')]
        self._write_lessons(recs)
        path = self.state / 'lessons.jsonl'
        audit = audit_workspace_lessons(path, self.ws, apply=False)
        self.assertEqual(audit['counts']['absent'], 1)
        self.assertEqual(audit['counts']['superseded'], 1)
        self.assertEqual(audit['counts']['supported'], 2)
        self.assertEqual(audit['counts']['total'], 4)
        # apply=False leaves the file untouched.
        self.assertFalse(self._read_lessons()[0].get('inactive'))
        audit = audit_workspace_lessons(path, self.ws, apply=True)
        recs = self._read_lessons()
        self.assertTrue(recs[0].get('inactive'))
        self.assertTrue(recs[3].get('inactive'))
        self.assertFalse(recs[1].get('inactive'))
        # load_workspace_lessons skips absent/inactive/superseded records.
        hint = load_workspace_lessons(self.state, str(self.ws))
        self.assertNotIn('sig1', hint)
        self.assertNotIn('sig3', hint)
        self.assertNotIn('sig4', hint)
        self.assertIn('sig2', hint)

    def test_audit_contradicts_and_cycle(self):
        from harness.sandbox import audit_workspace_lessons
        recs = [
            self._lesson(error_signature='sigA', fix_summary='Fix 1'),
            self._lesson(error_signature='sigA', fix_summary='Fix 2'),
            # supersede cycle: A -> B -> A
            self._lesson(error_signature='sigC', lesson_id='c1',
                         superseded_by='c2'),
            self._lesson(error_signature='sigC', lesson_id='c2',
                         superseded_by='c1'),
            # self-loop
            self._lesson(error_signature='sigD', lesson_id='d1',
                         superseded_by='d1'),
        ]
        self._write_lessons(recs)
        audit = audit_workspace_lessons(self.state / 'lessons.jsonl', self.ws)
        self.assertEqual(audit['counts']['contradicts'], 2)
        self.assertEqual(audit['counts']['superseded'], 3)
        self.assertEqual(audit['counts']['supported'], 0)

    def test_audit_no_file_returns_zeroes(self):
        from harness.sandbox import audit_workspace_lessons
        audit = audit_workspace_lessons(self.state / 'lessons.jsonl', self.ws)
        self.assertEqual(audit['counts']['total'], 0)


class OrderedCommitQueueTests(unittest.TestCase):
    def test_ordered_commit_queue_skipped_positions_do_not_strand_later_commits(self):
        import threading
        from harness.sandbox import OrderedCommitQueue
        queue = OrderedCommitQueue(total=2)
        events = []
        slot0_started = threading.Event()
        slot0_release = threading.Event()

        def commit_slot1():
            queue.commit(1, lambda: events.append('commit1'))
            events.append('returned1')

        def commit_slot0():
            def fn():
                slot0_started.set()
                slot0_release.wait(timeout=5)
                events.append('commit0')
                raise RuntimeError('slot0 failed')
            try:
                queue.commit(0, fn)
            except RuntimeError:
                events.append('abandoned0')

        # Slot 1 starts first and blocks behind slot 0 (strict order).
        t1 = threading.Thread(target=commit_slot1)
        t1.start()
        t0 = threading.Thread(target=commit_slot0)
        t0.start()
        self.assertTrue(slot0_started.wait(timeout=5))
        self.assertEqual(events, [])
        self.assertFalse(t1.is_alive() and 'commit1' in events)

        # Slot 0 raises: it must be marked abandoned so slot 1 unblocks.
        slot0_release.set()
        t0.join(timeout=5)
        t1.join(timeout=5)
        self.assertFalse(t0.is_alive())
        self.assertFalse(t1.is_alive())
        self.assertIn('commit0', events)
        self.assertIn('abandoned0', events)
        self.assertLess(events.index('commit0'), events.index('commit1'))
        self.assertIn('returned1', events)


class PlanWaveAtomicityTests(unittest.TestCase):
    def test_failed_sibling_node_patch_is_not_committed(self):
        """H-7: a failed node in a wave must not let successful siblings
        leak their patches into the shared plan directory."""
        import tempfile
        from pathlib import Path
        from harness.sandbox import execute_plan

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'test_a.py').write_text('a = 1\n')
            (root / 'test_b.py').write_text('b = 1\n')
            node0 = make_task(str(root), [str(root / 'test_a.py')])
            node0['task_id'] = 'node0'
            node0['mode'] = 'model'
            node0['test_argv'] = ['/bin/echo', 'node0']
            node1 = make_task(str(root), [str(root / 'test_b.py')])
            node1['task_id'] = 'node1'
            node1['mode'] = 'model'
            node1['test_argv'] = ['/bin/echo', 'node1']

            def fake_runner(node):
                if node['task_id'] == 'node0':
                    return {'task_id': 'node0', 'status': 'blocked',
                            'reason': 'boom'}
                return {'task_id': 'node1', 'status': 'succeeded',
                        'artifact': {'changes.patch': None,
                                     'after': {'test_b.py': 'b = 2\n'}}}

            plan = {'plan_id': 'wave-atomicity', 'directory': str(root),
                    'max_parallel': 2, 'nodes': [node0, node1]}
            out = execute_plan(plan, runner=fake_runner)

            self.assertEqual(out['status'], 'blocked')
            self.assertEqual(out['failed_node'], 'node0')
            self.assertEqual((root / 'test_b.py').read_text(), 'b = 1\n')


class TestH99SandboxActionFusionAndCriticQuotes(unittest.TestCase):
    """H-99: action fusion (in-loop test_argv) staging/registration, private
    tmp read allowlist, rejected-write hook skip, and evidence-preserving
    diff critic verdicts."""

    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.target = os.path.join(self.root, 'target.py')
        with open(self.target, 'w') as fh:
            fh.write('a = 1\n')
        self.task = make_task(self.root, [self.target])

    def _model_task(self, os_sandbox):
        task = dict(self.task)
        task['mode'] = 'model'
        task['test_argv'] = ['python3', '-m', 'unittest']
        task['os_sandbox'] = os_sandbox
        return task

    def test_private_tmp_read_allowlist(self):
        rules = rules_for(self.task)
        for resource in ('/tmp/hb-abc123def456/tmp/foo.txt',
                         '/private/tmp/hb-abc123def456/tmp/foo.txt'):
            self.assertEqual(effective_effect(rules, 'read', resource), 'allow',
                             resource)
        payload = {'data': [{'id': 'guarded_worker',
                             'steps': self.task['max_steps'],
                             'permissions': rules}]}
        verify_permissions(payload, self.task)

    def _projected_argv(self, run_dir):
        import json
        plugin = os.path.join(run_dir, '.opencode', 'plugin', 'harness_guard.ts')
        text = open(plugin, encoding='utf-8').read()
        line = next(l for l in text.splitlines() if l.startswith('const TEST_ARGV:'))
        return json.loads(line.split('=', 1)[1].strip().rstrip(';')), text

    def test_config_for_stages_test_argv_test_only_and_strict(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        test_only_dir = os.path.join(self.root, 'run-test-only')
        os.makedirs(test_only_dir)
        config_for(self._model_task('test_only'), run_dir=test_only_dir)
        argv, text = self._projected_argv(test_only_dir)
        self.assertIsNotNone(argv)
        self.assertTrue(argv)
        if is_seatbelt_available():
            self.assertEqual(argv[0], '/usr/bin/sandbox-exec')
        self.assertIn('python3', argv)

        strict_dir = os.path.join(self.root, 'run-strict')
        os.makedirs(strict_dir)
        config_for(self._model_task('strict'), run_dir=strict_dir)
        strict_argv, _ = self._projected_argv(strict_dir)
        self.assertEqual(strict_argv, ['python3', '-m', 'unittest'])
        for marker in ('const TEST_CWD: string | null =', 'const TEST_ENV: Record<string, string> ='):
            self.assertIn(marker, text)

    def test_plugin_registers_v2_tools_and_fusion_markers(self):
        run_dir = os.path.join(self.root, 'run-v2')
        os.makedirs(run_dir)
        stage_guard_plugin(run_dir, allowed_files=(self.target,),
                           read_only_files=(),
                           test_argv=['python3', '-m', 'unittest'],
                           test_cwd=self.root,
                           test_env={'PYTHONDONTWRITEBYTECODE': '1'})
        text = open(os.path.join(run_dir, '.opencode', 'plugin',
                                 'harness_guard.ts'), encoding='utf-8').read()
        for marker in ('api.tool.transform', 'reg.add', 'harness_multiedit',
                       'harness_apply_patch', '{ output: out, content',
                       'run_tests', 'cwd: TEST_CWD', 'ACTION FUSION'):
            self.assertIn(marker, text)
        self.assertIn('!isRejectedWrite', text)
        self.assertIn('const isRejectedWrite', text)

    def test_run_tests_executes_after_edit_when_bun_present(self):
        import shutil
        import subprocess
        bun = shutil.which('bun')
        if not bun:
            self.skipTest('bun not installed')
        run_dir = os.path.join(self.root, 'run-fusion')
        os.makedirs(run_dir)
        plugin = stage_guard_plugin(run_dir, allowed_files=(self.target,),
                                    read_only_files=(),
                                    test_argv=['/bin/echo', 'ok'],
                                    test_cwd=self.root, test_env={})
        plugin_dir = plugin.parent
        driver = plugin_dir / 'driver.ts'
        driver.write_text(
            'import pluginDefault from "./harness_guard.ts";\n'
            'const added: Record<string, any> = {};\n'
            'await pluginDefault.setup({ tool: { transform: async (fn: any) => fn({ add: (d: any) => { added[d.name] = d; } }) } });\n'
            'const tool: any = added["harness_multiedit"];\n'
            'if (!tool || typeof tool.execute !== "function") { throw new Error("NO_V2_TOOL"); }\n'
            'const res = await tool.execute({ filePath: process.argv[2],'
            ' edits: [{ oldString: "a = 1", newString: "a = 2" }], run_tests: true });\n'
            'console.log("OUT:" + JSON.stringify(res));\n', encoding='utf-8')
        proc = subprocess.run([bun, str(driver), self.target], cwd=str(plugin_dir),
                              capture_output=True, text=True, timeout=120)
        stdout = proc.stdout
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('ACTION FUSION: test_argv PASSED', stdout)
        self.assertIn('a = 2', open(self.target).read())

    def _fake_critic(self, verdict_payload):
        import contextlib
        import json

        class _Resp:
            def __init__(self, payload):
                self._payload = payload

            def read(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        raw = json.dumps({'choices': [{'message': {
            'content': json.dumps(verdict_payload)}}]}).encode('utf-8')

        @contextlib.contextmanager
        def _open(*args, **kwargs):
            yield _Resp(raw)

        return _open

    def _run_critic(self, verdict_payload):
        from unittest import mock
        from harness.sandbox import run_semantic_diff_critic
        diff = ("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n"
                "-print('old')\n+print('new')\n")
        task = {'prompt': '1. Replace the old print call.', 'model': 'm'}
        with mock.patch('urllib.request.urlopen', self._fake_critic(verdict_payload)):
            return run_semantic_diff_critic(task, diff,
                                            base_url='http://127.0.0.1:9/v1')

    def test_critic_accepts_verbatim_quote(self):
        out = self._run_critic({'verdict': 'fail',
                                'issues': ['hardcoded literal'],
                                'evidence': [{'quote': "print('new')"}]})
        self.assertEqual(out['verdict'], 'fail')
        self.assertNotIn('fallback_reason', out)

    def test_critic_rejects_fabricated_quote(self):
        out = self._run_critic({'verdict': 'fail',
                                'issues': ['hardcoded literal'],
                                'evidence': [{'quote': 'this quote is absent 12345'}]})
        self.assertEqual(out['verdict'], 'pass')
        self.assertEqual(out['fallback_reason'], 'unverified_evidence_quote')

    def test_critic_legacy_mock_without_evidence_kept(self):
        out = self._run_critic({'verdict': 'fail', 'issues': ['missing numbered requirement']})
        self.assertEqual(out['verdict'], 'fail')
        self.assertNotIn('fallback_reason', out)


class TestH100SandboxErgonomics(unittest.TestCase):
    def setUp(self):
        import base64
        import hashlib
        import json
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.base64 = base64
        self.hashlib = hashlib
        self.json = json

    def _entry(self, text):
        data = text.encode()
        return {'sha256': self.hashlib.sha256(data).hexdigest(),
                'base64': self.base64.b64encode(data).decode()}

    def _run_dir(self, state, run_id):
        run_dir = os.path.join(state, 'runs', run_id)
        os.makedirs(run_dir)
        return run_dir

    def _write(self, path, obj):
        with open(path, 'w') as fh:
            self.json.dump(obj, fh)

    def test_compile_task_spec_relative_paths_and_venv_symlink(self):
        from harness.sandbox import compile_task_spec
        os.makedirs(os.path.join(self.root, 'tests'))
        os.makedirs(os.path.join(self.root, 'pkg'))
        open(os.path.join(self.root, 'pkg', 'src.py'), 'w').write('x = 1\n')
        open(os.path.join(self.root, 'tests', 'test_src.py'), 'w').write('def test_x():\n    pass\n')
        os.makedirs(os.path.join(self.root, '.venv', 'bin'))
        os.symlink(sys.executable, os.path.join(self.root, '.venv', 'bin', 'python3'))
        task = compile_task_spec(directory=self.root, files=['pkg/src.py'],
                                 prompt='fix it', persist=False)
        self.assertEqual(task['files'], [os.path.join(self.root, 'pkg', 'src.py')])
        self.assertEqual(task['test_argv'][0], os.path.join(self.root, '.venv', 'bin', 'python3'))
        self.assertIn(os.path.join(self.root, 'tests', 'test_src.py'), task['test_argv'])
        self.assertIn('-q', task['test_argv'])
        self.assertNotEqual(task['test_argv'][0], os.path.realpath(sys.executable))

    def test_revert_and_apply_run_changes_cas(self):
        from unittest import mock
        from harness.proxy import GuardError
        from harness.sandbox import apply_run_changes, revert_run_changes
        state = self.root
        target = os.path.join(self.root, 'work.py')
        run_dir = self._run_dir(state, 'r1')
        self._write(os.path.join(run_dir, 'task.json'), {
            'task_id': 't1', 'directory': self.root, 'files': [target],
            'test_argv': ['/bin/true'], 'prompt': 'do', 'mode': 'model'})
        self._write(os.path.join(run_dir, 'result.json'), {'status': 'blocked', 'model': 'm'})
        v0 = {'sha256': self._entry('v0')['sha256'], 'base64': self._entry('v0')['base64']}
        v1 = self._entry('v1')
        self._write(os.path.join(run_dir, 'files.before.json'), {target: v0})
        self._write(os.path.join(run_dir, 'files.latest.json'), {target: v1})
        open(target, 'w').write('v1')
        with mock.patch('harness.sandbox.resolve_run_target',
                        lambda st, tg: os.path.join(str(st), 'runs', str(tg))):
            self.assertEqual(revert_run_changes('r1', state=state)['status'], 'reverted')
            self.assertEqual(open(target).read(), 'v0')
            self.assertEqual(apply_run_changes('r1', state=state)['status'], 'applied')
            self.assertEqual(open(target).read(), 'v1')
            open(target, 'w').write('rogue')
            with self.assertRaises(GuardError) as ctx:
                revert_run_changes('r1', state=state)
            self.assertEqual(str(ctx.exception), 'workspace_modified_since_run')

    def _resume_fixture(self, worktree):
        state = self.root
        run_id = 'wt1' if worktree else 'r1'
        run_dir = self._run_dir(state, run_id)
        origin = os.path.join(self.root, 'src.py')
        open(origin, 'w').write('v0')
        if worktree:
            wt_root = os.path.join(state, 'worktrees', run_id)
            wt_file = os.path.join(wt_root, 'src.py')
            os.makedirs(wt_root)
            open(wt_file, 'w').write('v1')
            task = {'task_id': 't1', 'directory': os.path.join(wt_root),
                    'files': [wt_file], 'origin_files': [origin],
                    'origin_directory': self.root, 'origin_hashes': {},
                    'test_argv': ['/bin/true'], 'prompt': 'do', 'mode': 'model'}
            snap_key = wt_file
        else:
            task = {'task_id': 't1', 'directory': self.root, 'files': [origin],
                    'test_argv': ['/bin/true'], 'prompt': 'do', 'mode': 'model'}
            snap_key = origin
        self._write(os.path.join(run_dir, 'task.json'), task)
        self._write(os.path.join(run_dir, 'result.json'),
                    {'status': 'blocked', 'reason': 'step_limit', 'model': 'm', 'cost': None})
        self._write(os.path.join(run_dir, 'files.before.json'),
                    {snap_key: self._entry('v0')})
        self._write(os.path.join(run_dir, 'files.latest.json'),
                    {snap_key: self._entry('v1')})
        return state, run_id, origin

    def test_resume_run_preserves_v0_baseline(self):
        from unittest import mock
        from harness.sandbox import resume_run
        for worktree in (False, True):
            with self.subTest(worktree=worktree):
                state, run_id, origin = self._resume_fixture(worktree)
                captured = {}

                def _fake_run_task(path, **kwargs):
                    captured.update(kwargs)
                    captured['path'] = path
                    return {'status': 'ok', 'cost': None}

                with mock.patch('harness.sandbox.resolve_run_target',
                                lambda st, tg: os.path.join(str(st), 'runs', str(tg))), \
                        mock.patch('harness.sandbox.settle_unsettled_run_for_operator',
                                   lambda *a, **k: None), \
                        mock.patch('harness.sandbox.run_task', _fake_run_task):
                    out = resume_run(run_id, state=state)
                self.assertEqual(out['status'], 'ok')
                baseline = captured['_baseline_files']
                self.assertEqual(baseline[origin]['base64'], self._entry('v0')['base64'])
                self.assertIsNone(captured['_seed_files'])
                manifest = self.json.loads(open(captured['path']).read())
                self.assertEqual(manifest['strategy'], 'single')
                self.assertFalse(manifest['auto_escalate'])
                self.assertNotIn('candidate_models', manifest)
                self.assertEqual(manifest['files'], [origin])

    def test_resume_run_clean_mode_seeds_latest_and_prior_cost_error(self):
        from unittest import mock
        from harness.proxy import GuardError
        from harness.sandbox import resume_run
        state, run_id, origin = self._resume_fixture(False)
        captured = {}

        def _fake_run_task(path, **kwargs):
            captured.update(kwargs)
            return {'status': 'ok'}

        with mock.patch('harness.sandbox.resolve_run_target',
                        lambda st, tg: os.path.join(str(st), 'runs', str(tg))), \
                mock.patch('harness.sandbox.settle_unsettled_run_for_operator',
                           lambda *a, **k: None), \
                mock.patch('harness.sandbox.run_task', _fake_run_task):
            resume_run(run_id, state=state, mode_from='clean')
        self.assertEqual(captured['_seed_files'][origin]['base64'],
                         self._entry('v1')['base64'])
        self.assertEqual(captured['_baseline_files'][origin]['base64'],
                         self._entry('v0')['base64'])

        def _boom(*a, **k):
            raise RuntimeError('unsettled')

        with mock.patch('harness.sandbox.resolve_run_target',
                        lambda st, tg: os.path.join(str(st), 'runs', str(tg))), \
                mock.patch('harness.sandbox.settle_unsettled_run_for_operator', _boom):
            with self.assertRaises(GuardError) as ctx:
                resume_run(run_id, state=state)
        self.assertEqual(str(ctx.exception),
                         'prior_cost_unknown_reconcile_before_retry')


class TestH100ResumablePlans(unittest.TestCase):
    def setUp(self):
        import base64
        import hashlib
        import json
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.state = os.path.join(self.root, 'state')
        os.makedirs(self.state)
        self.base64 = base64
        self.hashlib = hashlib
        self.json = json

    def _entry(self, text):
        data = text.encode()
        return {'sha256': self.hashlib.sha256(data).hexdigest(),
                'base64': self.base64.b64encode(data).decode()}

    def _write(self, path, obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            self.json.dump(obj, fh)

    def _node(self, task_id, files, depends_on=()):
        node = make_task(self.root, files)
        node['task_id'] = task_id
        node['mode'] = 'model'
        node['test_argv'] = [sys.executable]
        node['depends_on'] = list(depends_on)
        return node

    def test_auto_serialize_conflicts_splits_overlapping_wave(self):
        from harness.proxy import GuardError
        from harness.sandbox import validate_plan
        shared = os.path.join(self.root, 'shared.py')
        open(shared, 'w').write('x = 1\n')
        plan = {'plan_id': 'p1', 'directory': self.root, 'max_parallel': 2,
                'nodes': [self._node('n0', [shared]), self._node('n1', [shared])]}
        with self.assertRaises(GuardError) as ctx:
            validate_plan(dict(plan))
        self.assertEqual(str(ctx.exception),
                         'parallel_nodes_share_editable_files')
        out = validate_plan(dict(plan), auto_serialize_conflicts=True)
        self.assertEqual([len(w) for w in out['waves']], [1, 1])
        self.assertEqual(out['waves'][0][0]['task_id'], 'n0')
        self.assertEqual(out['waves'][1][0]['task_id'], 'n1')

    def test_wave_conflict_aborts_before_sibling_staged_payload(self):
        from pathlib import Path
        from harness.sandbox import execute_plan
        root = Path(self.root)
        a_file = root / 'a.py'
        b_file = root / 'b.py'
        a_file.write_text('a = 1\n')
        b_file.write_text('b = 1\n')
        artifact_dir = root / 'artifact_a'
        artifact_dir.mkdir()
        self._write(str(artifact_dir / 'files.before.json'),
                    {str(a_file): self._entry('a = 0\n')})
        self._write(str(artifact_dir / 'files.latest.json'),
                    {str(a_file): self._entry('a = 2\n')})

        def fake_runner(node):
            if node['task_id'] == 'nodeA':
                return {'task_id': 'nodeA', 'status': 'succeeded',
                        'artifact': str(artifact_dir)}
            return {'task_id': 'nodeB', 'status': 'succeeded',
                    'artifact': {'changes.patch': None,
                                 'after': {'b.py': 'b = 2\n'}}}

        plan = {'plan_id': 'p-atom', 'directory': self.root, 'max_parallel': 2,
                'nodes': [self._node('nodeA', [str(a_file)]),
                          self._node('nodeB', [str(b_file)])]}
        out = execute_plan(plan, runner=fake_runner)
        self.assertEqual(out['status'], 'blocked')
        self.assertEqual(out['failed_node'], 'nodeA')
        self.assertEqual(b_file.read_text(), 'b = 1\n')
        self.assertEqual(a_file.read_text(), 'a = 1\n')

    def test_resume_reuses_prefix_settles_and_escalates(self):
        from unittest import mock
        from harness.proxy import GuardError as HarnessGuardError
        from harness.sandbox import execute_plan
        root = self.root
        f_path = os.path.join(root, 'f.py')
        g_path = os.path.join(root, 'g.py')
        open(g_path, 'w').write('g = 1\n')
        open(f_path, 'w').write('v2\n')

        plan_id = 'p-resume'
        self._write(os.path.join(self.state, 'plans', f'{plan_id}.json'), {
            'plan_id': plan_id,
            'status': 'blocked',
            'waves': [
                {'wave': 0, 'nodes': {'w0': {
                    'status': 'succeeded',
                    'post_hashes': {f_path: self._entry('v1\n')['sha256']}}}},
                {'wave': 1, 'nodes': {'w1': {
                    'status': 'succeeded',
                    'post_hashes': {f_path: self._entry('v2\n')['sha256']}}}},
            ],
        })
        old_run = os.path.join(self.state, 'runs', 'old')
        os.makedirs(old_run)
        self._write(os.path.join(old_run, 'result.json'),
                    {'task_id': 'w2', 'status': 'blocked',
                     'reason': 'step_limit', 'model': 'm', 'cost': None})

        plan = {'plan_id': plan_id, 'directory': root, 'max_parallel': 2,
                'nodes': [self._node('w0', [f_path]),
                          self._node('w1', [f_path], depends_on=['w0']),
                          self._node('w2', [g_path], depends_on=['w1'])]}
        seen = []
        settle_calls = []

        def fake_runner(node):
            seen.append(dict(node))
            return {'task_id': node['task_id'], 'status': 'succeeded',
                    'cost': 0.25, 'steps': 4}

        def fake_settle(*args, **kwargs):
            settle_calls.append((args, kwargs))

        def fake_resolved_cost(path, data):
            raise HarnessGuardError(
                'prior_cost_unknown_reconcile_before_retry')

        with mock.patch('harness.sandbox.resolved_cost', fake_resolved_cost), \
                mock.patch('harness.sandbox.settle_unsettled_run_for_operator',
                           fake_settle):
            out = execute_plan(plan, state=self.state, resume=True,
                               escalate_failed=True, runner=fake_runner)

        self.assertEqual(out['status'], 'succeeded')
        by_id = {r['task_id']: r for r in out['node_results']}
        self.assertEqual(by_id['w0']['status'], 'reused_from_checkpoint')
        self.assertEqual(by_id['w1']['status'], 'reused_from_checkpoint')
        self.assertEqual(by_id['w2']['status'], 'succeeded')
        self.assertEqual(len(settle_calls), 1)
        self.assertEqual(str(settle_calls[0][0][0]), old_run)
        self.assertEqual(settle_calls[0][1].get('verified_by'), 'execute_plan')
        self.assertEqual(seen[0]['task_id'], 'w2')
        self.assertEqual(seen[0]['model'],
                         'openrouter/z-ai/glm-5.3')
        ck = self.json.loads(open(os.path.join(
            self.state, 'plans', f'{plan_id}.json')).read())
        self.assertEqual(ck['status'], 'succeeded')
        self.assertIn('total_cost', ck)
        self.assertIn('total_steps', ck)

    def test_unmocked_cli_quick_doctor_and_resume_escalate(self):
        import contextlib
        import io
        from unittest import mock
        from harness import cli
        from harness.routing import DEFAULT_MODEL, SMART_MODEL

        src = os.path.join(self.root, 'mod.py')
        tst = os.path.join(self.root, 'test_mod.py')
        open(src, 'w').write('x = 1\n')
        open(tst, 'w').write('def test_ok():\n    assert True\n')

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_q = cli.main([
                'quick', '-d', self.root, '-f', 'mod.py', '-r', 'test_mod.py',
                '-t', 'test_mod.py', '-p', 'Set x = 2', '--check',
                '--state-dir', self.state,
            ])
        self.assertEqual(rc_q, 0)
        compiled = self.json.loads(buf.getvalue())
        self.assertEqual(compiled['model'], DEFAULT_MODEL)
        self.assertEqual(compiled['max_steps'], 18)

        buf_doc = io.StringIO()
        with contextlib.redirect_stdout(buf_doc):
            rc_d = cli.main(['doctor', '--state-dir', self.state, '--json'])
        self.assertEqual(rc_d, 0)
        doc = self.json.loads(buf_doc.getvalue())
        self.assertIn('rolling_slo', doc)

        run_id = 'a' * 32
        rdir = os.path.join(self.state, 'runs', run_id)
        os.makedirs(rdir)
        self._write(os.path.join(rdir, 'task.json'), compiled)
        self._write(os.path.join(rdir, 'result.json'), {
            'task_id': compiled['task_id'], 'status': 'blocked',
            'reason': 'step_limit', 'model': DEFAULT_MODEL, 'cost': 0.01,
            'started_at': 100.0,
        })
        self._write(os.path.join(rdir, 'files.before.json'),
                    {src: self._entry('x = 1\n')})
        self._write(os.path.join(rdir, 'files.latest.json'),
                    {src: self._entry('x = 1\n')})

        captured_manifest = {}

        def fake_run_task(manifest_path, **kwargs):
            captured_manifest.update(self.json.loads(open(manifest_path).read()))
            return {'status': 'validation_passed_review_required', 'cost': 0.05}

        buf_res = io.StringIO()
        with mock.patch('harness.sandbox.run_task', side_effect=fake_run_task), \
                contextlib.redirect_stdout(buf_res):
            rc_r = cli.main([
                'resume', run_id, '--state-dir', self.state,
                '--escalate', '--note', 'Finish edge case',
            ])
        self.assertEqual(rc_r, 0)
        self.assertEqual(captured_manifest['model'], SMART_MODEL)
        self.assertGreaterEqual(captured_manifest['max_steps'], 28)
        self.assertGreaterEqual(captured_manifest['max_cost_usd'], 0.50)
        self.assertIn('Finish edge case', captured_manifest['prompt'])

        locks_dir = os.path.join(self.state, 'locks')
        os.makedirs(locks_dir, exist_ok=True)
        stale_lock = os.path.join(locks_dir, 'stale.lock')
        held_lock = os.path.join(locks_dir, 'held.lock')
        fresh_lock = os.path.join(locks_dir, 'fresh.lock')
        for lp in (stale_lock, held_lock, fresh_lock):
            with open(lp, 'w', encoding='utf-8') as fh:
                fh.write('')
        import fcntl
        import time
        old_ts = time.time() - 8 * 3600
        os.utime(stale_lock, (old_ts, old_ts))
        os.utime(held_lock, (old_ts, old_ts))
        held_fd = os.open(held_lock, os.O_RDWR)
        try:
            fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            buf_gc = io.StringIO()
            with contextlib.redirect_stdout(buf_gc):
                rc_gc = cli.main(['gc', '--state-dir', self.state, '--lock-age-hours', '6', '--json'])
            self.assertEqual(rc_gc, 0)
            gc_res = self.json.loads(buf_gc.getvalue())
            self.assertEqual(gc_res['locks_removed'], 1)
            self.assertEqual(gc_res['locks_active'], 1)
            self.assertGreaterEqual(gc_res['locks_recent_kept'], 1)
            self.assertFalse(os.path.exists(stale_lock))
            self.assertTrue(os.path.exists(held_lock))
            self.assertTrue(os.path.exists(fresh_lock))
        finally:
            os.close(held_fd)


if __name__ == '__main__':
    unittest.main()
