# H-100: Zero-Toil Operator & Architect Ergonomics (+ Slow-Drip & Seatbelt Fixes)

- **Status:** in-progress
- **Source:** `c9d26d4f-9521-4167-a281-b17c55ad4264`
- **Empirical Baseline:** 3,256 supervised runs (`639` runs in last 7 days; `229` overlapping parallel runs; `150` blocked runs leaving non-empty `changes.patch`; `68` manual same-`task_id` escalations; `1,470 ms` per-run APFS scan overhead across `runs/*/result.json`).

---

## 1. End-to-End Mechanics & State Flow

```mermaid
flowchart LR
    subgraph Entry["1. Zero-JSON & Target-Resolved Entry (harness/cli.py + opencode_guard.py)"]
        Q["harness quick -d <dir> -f rel.py -t tests/test_sandbox.py -p -<br/>compile_task_spec() -> <state>/manifests/<task_id>.json"]
        R["harness resume [@last-failed | task_id | run_prefix] --escalate<br/>resolve_run_target() -> reconstruct_origin_task()"]
        V["harness revert / diff --apply / inspect / doctor / provenance"]
        P["harness plan <dag.json> [--resume] [--escalate-failed] [--auto-serialize]"]
    end

    Q --> IDX
    R -->|"1. settle_unsettled_run_for_operator() on prior_cost_unknown<br/>2. v0 baseline + v1 _seed_files + _cas_hashes inside run_task locks()"| IDX
    P -->|"Contiguous prefix post_hashes in <state>/plans/<plan_id>.json"| IDX

    subgraph IDX["2. O(1) Incremental State Index (<state>/index.sqlite WAL)"]
        I1["StateRunIndex.sync(state_dir)<br/>lstat(result + recon + task + traces) + 2s dirty window + BEGIN IMMEDIATE"]
        I2["Authoritative FinOps re-read on matching task_id result.json + billing-reconciliation.json"]
    end

    IDX --> SUP["3. Supervisor & Sandbox (harness/sandbox.py)"]
    SUP -->|"openrouter_proxy"| PRX["4. L7 Guard Proxy (harness/proxy.py)<br/>TTFT + Phase-B Wall Cap (95s + SSE error frame) + Slow-Drip (<8 tok/s over >60s) Demotion"]
    SUP -->|"seatbelt-test.sb + stop_group EPERM-safe"| TST["5. Validation & Salvage Micro-Repair"]
    TST --> PROV["6. Herdr Actions + Provenance Trailer -> ship_mr.py"]
```

### Step-by-step execution by subsystem

1. **Baseline Reliability Fixes from 3-Day Telemetry (`H-100.0`):**
   - **Darwin Seatbelt `EPERM` (`PermissionError`) guard in `stop_group` & Worker-Thread `interruptions` guard (`harness/sandbox.py:2596-2610, 2637-2645`):**
     - When `execute` (`harness/sandbox.py:2647-2652`) exits `owned_process` (`harness/sandbox.py:2628-2635`) after `sandbox-exec` (`seatbelt-test.sb`) completes `pytest`, XNU `killpg()` can raise `PermissionError` (`EPERM`) if a sandboxed grandchild is an exiting zombie in the process group. `stop_group(proc)` catches `PermissionError` alongside `ProcessLookupError` on `os.killpg(proc.pid, sig)` and, if `proc.poll() is None`, falls back to `proc.send_signal(sig)` (catching `(ProcessLookupError, PermissionError)`), preventing `salvage_validation_started` (`harness/sandbox.py:4449-4466`) from aborting with `reason="PermissionError"` and `test_return_code=None`.
     - `interruptions()` (`harness/sandbox.py:2637-2645`) short-circuits (`if threading.current_thread() is not threading.main_thread(): yield; return`) before calling `signal.signal(...)` so parallel wave worker threads in `execute_plan`'s `ThreadPoolExecutor` (`harness/sandbox.py:5665-5668`) calling `run_task` (`harness/sandbox.py:4303`) never fail with `ValueError('signal only works in main thread')`.
   - **Phase-B SSE Slow-Drip Demotion, Wall-Clock Stream Cap & Dual-Patch Precedence (`harness/proxy.py:378-403, 1231, 1411-1557`):**
     - Defines module-level defaults and mutable globals exclusively in `harness/proxy.py` (never defined in `report`, `telemetry`, or `sandbox` so `opencode_guard.py` re-exports keep `_proxy` authoritative, and never coupled to `PROVIDER_LATENCY_THRESHOLD_SECONDS = 25.0`, preserving `tests/test_harness.py:10667-10680` and `test_opencode_reliability.py:944-966`):
       - `_DEFAULT_LATENCY_THRESHOLD_SECONDS = 25.0` / `PROVIDER_LATENCY_THRESHOLD_SECONDS = 25.0`,
       - `_DEFAULT_TTFT_TIMEOUT_SECONDS = 20.0` / `PROVIDER_TTFT_TIMEOUT_SECONDS = 20.0`,
       - `_DEFAULT_STREAM_DURATION_THRESHOLD_SECONDS = 60.0` / `PROVIDER_STREAM_DURATION_THRESHOLD_SECONDS = 60.0`,
       - `_DEFAULT_MIN_STREAM_TOK_PER_SEC = 8.0` / `PROVIDER_MIN_STREAM_TOK_PER_SEC = 8.0`,
       - `_DEFAULT_MAX_STREAM_SECONDS = 95.0` / `PROVIDER_MAX_STREAM_SECONDS = 95.0`.
       Each `_effective_*()` helper checks `if <CONST> != _DEFAULT_<CONST>: return <CONST>` FIRST (so `unittest.mock.patch('harness.proxy.<CONST>', ...)` works even when `opencode_guard` was already imported in the same pytest process, preserving `tests/test_harness.py:10887-10902`), then checks `og = sys.modules.get('opencode_guard')` if `getattr(og, '<CONST>', _DEFAULT_<CONST>) != _DEFAULT_<CONST>`, else returns `<CONST>`.
     - **Removes premature pre-stream sticky pinning:** Deletes the pre-stream `_record_healthy_sticky(degraded_provider[0])` call at `harness/proxy.py:1415-1416` so an unproven or mid-stream-failing provider is never written to `self.server.sticky_provider` or `provider_health.json` before body streaming completes cleanly.
     - **Phase-B socket wall-clock cap + in-band SSE error frame (`harness/proxy.py:1231, 1469-1533`):**
       Initializes `stream_start = 0.0` at `harness/proxy.py:1231` (set to `time.monotonic()` when `is_sse` starts). Inside the Phase-B `while True:` loop (`harness/proxy.py:1469`), when `is_sse`:
       1. Computes `inter_chunk_timeout = min(float(self.server.request_timeout), max(float(_effective_ttft_timeout()), 30.0))` and `remaining_stream = float(_effective_max_stream_seconds()) - (time.monotonic() - stream_start)`.
       2. Tightens `sock.settimeout(max(0.05, min(inter_chunk_timeout, remaining_stream)))` before `resp.readline()` when `remaining_stream > 0`.
       3. If `remaining_stream <= 0`, or if `resp.readline()` raises `(TimeoutError, socket.timeout)` once `(time.monotonic() - stream_start) >= float(_effective_max_stream_seconds())`, intercepts inside Phase-B (without escaping to outer `except OSError:` at `harness/proxy.py:1578`): sets `entry['error'] = 'sse_stream_wall_timeout'`, calls `_mark_degraded(degraded_provider[0])`, records `guard.slow_stream_demotion` span, emits an in-band SSE error frame `b'data: {"error":{"message":"sse_stream_wall_timeout","code":504}}\n\n'` to `self.wfile` (wrapped in `try ... except OSError: pass`) so OpenCode's `EventSourceParserStream` sees an explicit stream failure instead of clean HTTP/1.0 EOF, and `break`s.
     - **Real-time streamed volume & `/responses` token parsing (`harness/proxy.py:378-379, 1432-1532`):**
       1. Extends `_apply_usage_obj` and regex fallback to parse `/responses` `usage.output_tokens` / `usage.input_tokens` alongside `completion_tokens` / `prompt_tokens`.
       2. Tracks real-time `streamed_delta_chars` (sum of string lengths across `choices[*].delta` `content`, `reasoning`, `reasoning_content`, `tool_calls[*].function.arguments`, and `/responses` `delta` text) plus `sse_delta_chunks` (count of non-empty delta SSE events), computing `effective_comp_tokens = int(entry.get('completion_tokens') or 0) or max(streamed_delta_chars // 4, sse_delta_chunks)`.
     - **Ordered post-stream settlement (`harness/proxy.py:1553-1556`):**
       Computes `total_stream_elapsed = time.monotonic() - attempt_start` and `gen_window = max(0.1, total_stream_elapsed - first_byte_elapsed)`:
       1. `if first_byte_elapsed > _effective_latency_threshold(): _mark_degraded(degraded_provider[0])`
       2. `elif entry and entry.get('error') == 'sse_stream_wall_timeout': pass` (already demoted in Phase-B)
       3. `elif is_sse and total_stream_elapsed > _effective_stream_duration_threshold() and (effective_comp_tokens / gen_window) < _effective_min_stream_tps():` calls `_mark_degraded(degraded_provider[0])` and records `guard.slow_stream_demotion` span
       4. `elif status == 200 and degraded_provider[0] and not (entry and entry.get('error')): _record_healthy_sticky(degraded_provider[0])`.

2. **Zero-JSON Inline Task Compiler & `harness quick` (`H-100a`):**
   - **Strict boundary preservation:** `validate_task(raw)` (`harness/sandbox.py:1162-1347`) keeps all low-level H-10 invariants unchanged (relative `files` and non-absolute `test_argv[0]` still raise `GuardError`, preserving `test_opencode_guard.py:117-128`).
   - **Venv symlink preservation in `_python_has_pytest` & `isolated_worktree` (`harness/sandbox.py:129-141, 3276-3283`):**
     - In `_python_has_pytest(python_bin)` (`harness/sandbox.py:129-141`), keys `_PYTEST_PROBE_CACHE` by `_canonical_exec_path(python_bin)` (`str(Path(python_bin).parent.resolve() / Path(python_bin).name)` when `Path(python_bin).is_absolute()`, else `shutil.which(str(python_bin)) or str(python_bin)`) instead of `os.path.realpath(str(python_bin))`, preventing `.venv/bin/python3` symlinks and their underlying Homebrew/system base interpreter from poisoning each other's pytest probe cache or detaching `pyvenv.cfg`.
     - In `isolated_worktree.remap(argv)` (`harness/sandbox.py:3276-3283`), for each argument `x`, computes `cand = x.replace(prefix, str(wt_root))`. When `cand != x`, splits `base_x = x.split('::', 1)[0]` and `base_cand = cand.split('::', 1)[0]`; if `Path(base_x).is_file()` and `not Path(base_cand).exists()` and `base_cand not in wt_files` (e.g. gitignored `<repo_root>/.venv/bin/pytest`), preserves `x` unchanged so detached git worktrees execute the origin repo's `.venv` binary while tracked test paths inside `wt_root` remap cleanly.
   - **High-level compiler `compile_task_spec(...) -> dict` (`harness/sandbox.py`):**
     Accepts ergonomic inputs (`directory=None`, `files=()`, `read_only_files=()`, `test_targets=()`, `test_argv=None`, `prompt=''`, `task_id=None`, `model=None`, `worktree=False`, `escalate=False`, `state=None`, `persist=True`, `extra_fields=None`):
     1. Resolves `directory = Path(directory or os.getcwd()).resolve()` (raising `GuardError('invalid_working_directory')` if not an existing dir).
     2. Resolves each entry in `files` and `read_only_files`: relative paths join against `directory`, rejecting wildcards (`*?`) and NUL bytes.
     3. Builds canonical absolute `test_argv` when `test_argv` is omitted, canonicalizing executable paths strictly via `_canonical_exec_path(p) = str(p.parent.resolve() / p.name)` (NEVER calling `p.resolve()` or `os.path.realpath()` on the leaf executable symlink so `pyvenv.cfg` venv activation stays intact):
        - Walks candidate roots `[directory, *([Path(git_root)] if git_root else []), *list(directory.parents)[:4]]` (deduplicated) checking `(root / '.venv/bin/pytest')` (`is_file()` + `os.X_OK` -> `[_canonical_exec_path(p)]`) then `(root / '.venv/bin/python3')` and `(root / '.venv/bin/python')` (`is_file()` + `os.X_OK` + `_python_has_pytest(p)` -> `[_canonical_exec_path(p), '-m', 'pytest']`).
        - If no `.venv` matches, checks `_python_has_pytest(sys.executable)` -> `[_canonical_exec_path(Path(sys.executable)), '-m', 'pytest']`, else checks `w = shutil.which('pytest')` -> `[_canonical_exec_path(Path(w))]`, else raises `GuardError('test_runner_missing_pytest')`.
        - Resolves `test_targets` against `directory` (preserving `::nodeid` suffixes). If both `test_argv` and `test_targets` are omitted, infers existing `tests/test_<stem>.py` or `test_<stem>.py` under `directory` / git root for each `<stem>` in `files` (or `f` itself when `f` is already a `test_*.py` / `*_test.py` file); if zero test files match, raises `GuardError('test_target_not_inferred')`.
        - Appends `['-q', '--tb=short', '--no-header', *resolved_targets]`.
     4. Synthesizes `task_id` when omitted (`<project_slug>-<first_stem>-<unix_ts_base36>` sanitized to `^[A-Za-z0-9_-]{1,100}$`), sets `strategy='best_of_2', auto_escalate=True` when `escalate=True`, merges `extra_fields`, validates via `validate_task(...)`, and when `persist=True` creates `(Path(state or STATE) / 'manifests').mkdir(parents=True, exist_ok=True, mode=0o700)` before writing `<task_id>.json` via `private_write`.
   - **CLI wiring (`harness/cli.py` & `harness/sandbox.py:main()`):**
     - `harness quick` in `harness/cli.py` (`-d/--directory`, `-f/--files`, `-r/--read-only`, `-t/--test`, `-p/--prompt` with `-` reading stdin, `--prompt-file`, `--id`, `--model`, `--worktree`, `--escalate`, `--check`/`--dry-run`, `--state-dir`).
     - In `harness/sandbox.py:main()` (`5778-5821`), preserves exact positional parsing when `sys.argv[1] in ('run', 'check', 'inspect', 'reconcile')` and delegates `'quick'`, `'resume'`, `'revert'`, `'diff'`, `'doctor'`, `'provenance'` to `harness.cli.main(sys.argv[1:])`.

3. **Universal Target Resolution, Checkpoint Resume, Escalation & Safe Revert (`H-100b`):**
   - **`resolve_run_target(state_dir, target: str | Path | None = '@latest') -> Path` (`harness/report.py`):**
     1. Rejects empty/dot strings immediately: if `isinstance(target, str) and target.strip() in ('', '.', '..'): raise GuardError('run_target_not_found')`.
     2. Explicit filesystem path (`isinstance(target, Path)` or (`isinstance(target, str)` and (`'/'` in `target` or `'\\'` in `target`))): resolves `p = Path(target)` (using `p.parent` if `p.name == 'result.json'`), returning `p.resolve()` if `(p / 'result.json').is_file()`, else raising `GuardError('run_target_not_found')`.
     3. Bare single-segment local CWD run dir check: if `isinstance(target, str)` and `(Path(target) / 'result.json').is_file()`, returns `Path(target).resolve()`; otherwise falls through to `runs_dir = Path(state_dir) / 'runs'` (so a `task_id` like `'harness'` or `'tests'` matching a CWD folder never fails prematurely).
     4. Helper `_recency_key(res, mtime_ns)`: returns `(float(sa) if isinstance(sa := res.get('started_at'), (int, float)) and not isinstance(sa, bool) and math.isfinite(sa) else mtime_ns / 1e9, mtime_ns)`.
     5. Symbolic selectors (`@latest`, `@last-failed`, `@last-passed`): filters `not _is_ephemeral_test_run(result)` AND `status != 'configuration_verified_no_model_call'`, ordering by `_recency_key` (`@last-failed` requires `status == 'blocked'`; `@last-passed` requires `status in _RESOLVED_STATUSES`).
     6. Unified `run_id` / `task_id` / 32-hex-UUID prefix resolution under `runs_dir`:
        - Scans readable `(run_dir, result, mtime_ns)` in `runs_dir`:
          - `exact_id_match`: `run_dir.name == target`
          - `task_matches`: `result.get('task_id') == target` (split into `non_check_task` where `status != 'configuration_verified_no_model_call'` and `check_only_task`)
          - `hex_prefix_matches`: when `re.fullmatch(r'[0-9a-f]{8,32}', target)` and `re.fullmatch(r'[0-9a-f]{32}', run_dir.name)` and `run_dir.name.startswith(target)` and `status != 'configuration_verified_no_model_call'`
        - Partitions `non_check_task` and `id_candidates` (`exact_id_match` excluding `--check` when `non_check_task` exists, union `hex_prefix_matches`) into real (`not _is_ephemeral_test_run`) vs ephemeral, using ephemeral candidates ONLY when zero real candidates exist across both sets.
        - If active `task_candidates` is non-empty AND active `id_candidates` contains any run with `result.get('task_id') != target`, raises `GuardError('ambiguous_run_target')`.
        - If active `task_candidates` is non-empty, returns newest by `_recency_key`.
        - If `check_only_task` is non-empty and `exact_id_match` is None, raises `GuardError('run_target_not_found')` without falling through to hex prefixes.
        - If `exact_id_match` is present (and non-ambiguous), returns `exact_id_match.resolve()`.
        - If `len(active_id_candidates) == 1`, returns `active_id_candidates[0].resolve()`; if `> 1`, raises `GuardError('ambiguous_run_target')`; else raises `GuardError('run_target_not_found')`.
   - **State-root alignment helper:** In `resume_run`, `revert_run_changes`, and `apply_run_changes`, when `state is None` and `run_dir.parent.name == 'runs'`, derives `effective_state = run_dir.parent.parent`; when `state` IS explicitly supplied, verifies `run_dir.resolve().parent == (Path(state).resolve() / 'runs')` (else `GuardError('run_outside_journal')`).
   - **Worktree-aware origin reconstruction `reconstruct_origin_task(run_dir: Path) -> tuple[dict, dict[str, str]]` (`harness/sandbox.py`):**
     Reads `run_dir / 'task.json'`, remaps `wt_files -> origin_files` (`path_map`), derives `(wt_root, repo_root)` from `run_dir` and `_find_git_repo_root(origin_directory)` (reversing `str(wt_root) -> str(repo_root)` across `test_argv`, `command_argv`, and `prompt`), restores `read_only_files = list(task.get('explicit_read_only_files', []))`, pops `'explicit_read_only_files'`, pops `'enable_diff_critic'` whenever `not task.get('_explicit_diff_critic')`, pops `'_explicit_diff_critic'`, `'origin_files'`, `'origin_hashes'`, `'origin_directory'`, `'file_aliases'`, `'read_only_file_aliases'`, and strips any prior `\n\n[CHECKPOINT_HANDOFF from run ` suffix from `prompt`.
   - **Lossless CAS-Guarded `revert_run_changes` & `apply_run_changes` (`harness/sandbox.py`):**
     - `revert_run_changes(target, *, state=None, force=False)` loads true pre-chain baseline `v0` (`run_dir / 'baseline_before_resume.json'` if present, else `run_dir / 'files.before.json'`) and `files.latest.json`, remaps keys via `path_map`, acquires `locks(effective_state, target_paths, task_id)`, verifies live SHA-256 on disk is in `{v0[k]['sha256'], before[k]['sha256'], latest[k]['sha256']}` unless `force=True` (`GuardError('workspace_modified_since_run')`), restores exact `v0` base64 bytes (unlinking files where `v0[k]['base64'] is None`), and emits `event(run_dir, 'workspace_reverted', force=force)`.
     - `apply_run_changes(target, *, state=None, force=False)` verifies live SHA-256 on disk is in `{v0[k]['sha256'], before[k]['sha256'], latest[k]['sha256']}` unless `force=True`, writes/unlinks exact `latest` bytes, and emits `event(run_dir, 'workspace_patch_applied', force=force)`.
   - **Operator Unsettled-Run FinOps Settlement `settle_unsettled_run_for_operator` & `resolved_cost` hardening (`harness/finops.py:210-225, 257-420`):**
     Keeps default `build_unexposed_settlement_evidence` and `reconcile_run` contracts unchanged (`tests/test_harness.py:3677-3689`, `test_opencode_reliability.py:72-96`):
     1. Identifies unsettled runs strictly by `resolved_cost(result_path, result)` raising `GuardError('prior_cost_unknown_reconcile_before_retry')`.
     2. Inside `settle_unsettled_run_for_operator` under `locks(state, [], task_id)`, re-checks `(run_dir / 'billing-reconciliation.json').exists()` or `result.get('cost') is not None` first and returns `{'already_reconciled': True, 'cost': resolved_cost(result_path, result)}` immediately without mutating `result.json`.
     3. If `result.get('status') == 'pending'`, checks `pid = result.get('supervisor_pid')`; when `not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 1)` or `os.kill(pid, 0)` raises `ProcessLookupError`, transitions `result.json` to `status='blocked', reason=(result.get('reason') or 'orphaned_supervisor'), finished_at=time.time()` before computing `result_sha256`.
     4. Hardens `resolved_cost` (`harness/finops.py:218-224`): includes `*(result.get('session_ids') or ())` in `valid_sids`, permits `data.get('session_id') is None` strictly when `not valid_sids and (data.get('evidence') or {}).get('allow_operator_cap_fallback') is True`, and replaces `result.get('observed_cost', 0)` with `(result.get('observed_cost') or 0)` in both `resolved_cost` (`223`) and `_reconcile_locked` (`408`).
     5. In `_reconcile_locked` (`harness/finops.py:340-409`), when `evidence.get('allow_operator_cap_fallback') is True` with non-empty `verified_by` and `mapping_source`: accepts empty-ledger `conservative_step_cap` when `requests.json` and `session_v2` are both absent; permits `resolution == 'conservative_step_cap'` on `row.get('state') != 'finished'` even when `row.get('cost') is not None` provided `cap + 1e-10 >= number(row['cost'], 'local_request_cost')` (covering failed/in-flight unexposed rows in `opencode.db` while leaving default `reconcile_run` on `tests/test_harness.py:3687` unchanged); falls back to `operator_aborted_stream_cap` (`max(pentry.get('stream_cost') or 0.0, row.get('cost') or 0.0, step_cap)`) both on `fetch(gid)` `GuardError` AND when `fetch(gid)` returns HTTP 200 with missing finish reason or `total_cost is None` (before line `401`); and floors settled `total` at `max(total, obs_cost)`.
   - **Pre-Chain Baseline `v0` Anchoring in `resume_run` & `run_task` (`harness/sandbox.py:4280-4460`):**
     1. Resolves `prev_run_dir = resolve_run_target(effective_state, target)` and `origin_task, path_map = reconstruct_origin_task(prev_run_dir)`. Refuses if `prev_result['status'] in _RESOLVED_STATUSES` unless `force=True` (`GuardError('run_already_passed')`).
     2. Settles any prior runs of `origin_task['task_id']` where `resolved_cost` raises `prior_cost_unknown_reconcile_before_retry` via `settle_unsettled_run_for_operator`.
     3. Loads true pre-chain baseline `v0` (`prev_run_dir / 'baseline_before_resume.json'` if present, else `prev_run_dir / 'files.before.json'`, remapped via `path_map`), `before_snap` (`prev_run_dir / 'files.before.json'`, remapped), and candidate `v1` (`prev_run_dir / 'files.latest.json'`, remapped). Builds `cas_hashes = {k: {v0[k]['sha256'], before_snap[k]['sha256'], v1[k]['sha256']} for k in origin_task['files']}`. Decodes `v1` to a temp dir and runs `check_allowed_files_syntax` when `v1 != v0` and `mode_from != 'clean'`; selects `seed_v1 = v1` if syntax-clean (and `mode_from in ('auto', 'checkpoint')`), else `None` (clean restart from `v0`).
     4. Passes `_baseline_files=v0, _seed_files=seed_v1, _cas_hashes=cas_hashes, _force_cas=force` directly into `run_task`:
        - Inside `run_task`'s own `locks()` (zero lock-release TOCTOU window!): verifies live SHA-256 of each `k` in `origin_files` is in `_cas_hashes[k]` unless `_force_cas=True` (`GuardError('workspace_modified_since_run')` — accepting live `v1` on disk even when `seed_v1 is None` under `--from clean` or syntax fallback!).
        - For `worktree=False`: writes `v0` bytes first so `hashes_before`, `files.before.json`, `before/`, and `originals` capture true baseline `v0`, writes `baseline_before_resume.json` (`v0`), then if `_seed_files` is set writes `seed_v1` onto `task['files']` and calls `capture_files(run_dir, tracked)` before `model_run`.
        - For `worktree=True`: `isolated_worktree` leaves main-tree `origin_files` (`v0`) untouched (`origin_hashes = _fh(task['origin_files'])`), copies `v0` into `wt_files` so lines `4332-4339` record `v0` in `hashes_before`, `files.before.json`, and `baseline_before_resume.json`, and immediately after line `4339` writes `seed_v1` onto `wt_files` + calls `capture_files(run_dir, tracked)`.
     5. Clamps limits against `effective_limits = SMART_TIER_LIMITS if is_smart_tier_model(selected_model) else LIMITS` (auto-populating `limit_reason` whenever any limit exceeds `effective_limits[k][0]`), forces `strategy='single', auto_escalate=False`, pops `'candidate_models'`, and returns the `result` dict from `run_task(..., _return_result=True)`.

4. **Incremental SQLite Run Index `StateRunIndex` (`H-100c`, `1,470 ms -> <10 ms`):**
   - **Schema (`<state_dir>/index.sqlite`, `sqlite3.connect(..., timeout=3.0, isolation_level=None)`, `PRAGMA busy_timeout = 3000` executed BEFORE `PRAGMA journal_mode = WAL` and DDL, `0o600`):**
     Table `run_index`:
     - `run_id TEXT PRIMARY KEY`
     - `result_mtime_ns INTEGER NOT NULL`, `result_ctime_ns INTEGER NOT NULL`, `result_size INTEGER NOT NULL`, `result_ino INTEGER NOT NULL`
     - `recon_mtime_ns INTEGER NOT NULL`, `recon_ctime_ns INTEGER NOT NULL`, `recon_size INTEGER NOT NULL`, `recon_ino INTEGER NOT NULL`
     - `task_mtime_ns INTEGER NOT NULL DEFAULT 0`, `task_ctime_ns INTEGER NOT NULL DEFAULT 0`, `task_size INTEGER NOT NULL DEFAULT 0`, `task_ino INTEGER NOT NULL DEFAULT 0`
     - `traces_mtime_ns INTEGER NOT NULL DEFAULT 0`, `traces_ctime_ns INTEGER NOT NULL DEFAULT 0`, `traces_size INTEGER NOT NULL DEFAULT 0`, `traces_ino INTEGER NOT NULL DEFAULT 0`
     - `corrupt_reason TEXT` (`NULL`, `'unreadable_cost_journal'`, or `'invalid_cost_journal'`)
     - `is_ephemeral INTEGER NOT NULL DEFAULT 0`
     - `task_id TEXT`, `project TEXT`, `directory TEXT`, `model TEXT`, `mode TEXT`, `status TEXT`, `reason TEXT`, `salvaged_from TEXT`
     - `started_at REAL`, `finished_at REAL`, `duration_seconds REAL`, `steps INTEGER`
     - `cost REAL`, `observed_cost REAL`, `micro_repair_attempted INTEGER`, `zero_edit INTEGER`, `plugin_inactive INTEGER`
     - `editable_files_json TEXT`, `tool_errors_json TEXT`, `reads_before_edit INTEGER`
     Indexes: `idx_run_task(task_id, started_at)`, `idx_run_project(project, started_at)`, `idx_run_started(started_at)`, `idx_run_status(status, started_at)`.
   - **Concurrency-, coarse-clock- & tamper-safe `sync(state_dir)` (`harness/report.py`):**
     1. Records `sync_started_ns = time.time_ns()`, scans `os.scandir(runs_dir)`, and calls `os.lstat` on `result.json`, `billing-reconciliation.json`, `task.json`, and `traces.jsonl` (`(0,0,0,0)` when absent via `FileNotFoundError` and `not os.path.islink(p)`).
     2. Marks a run dirty if its 16-tuple `lstat` signature differs from `run_index` OR if `max(result_mtime_ns, result_ctime_ns) >= sync_started_ns - 2_000_000_000` (2-second recency window guaranteeing detection of same-tick, same-size in-place `open(res_path, 'w')` corruptions or `task_id` edits on coarse-clock filesystems).
     3. Missing `result.json` (`FileNotFoundError` when `not os.path.islink(res_path)`) is skipped/marked for stale-row cleanup and NEVER sets `corrupt_reason` (`tests/test_harness.py:3801`). Unreadable/broken-symlink/directory/bad-UTF8/bad-JSON sets `corrupt_reason = 'unreadable_cost_journal'`; non-dict JSON sets `corrupt_reason = 'invalid_cost_journal'`.
     4. Only when dirty or deleted rows exist does `sync()` execute `BEGIN IMMEDIATE`, re-`os.lstat` each candidate `run_dir`'s 4 tracked files under the write lock (re-parsing if `lstat` drifted during the pre-lock window, or executing `DELETE` only if `not os.path.lexists(runs_dir / rid / 'result.json')`), and execute an unconditional `INSERT ... ON CONFLICT(run_id) DO UPDATE`.
     5. `prior_cost(state, task_id)` (`harness/finops.py:554-566`) raises `GuardError(corrupt_reason)` if any row has `corrupt_reason IS NOT NULL`, queries all `run_id`s with `task_id = ?` (without `is_ephemeral` filtering), re-reads `result.json` from disk before calling `resolved_cost(path, result)`, and falls back to raw `glob('*/result.json')` on `sqlite3.Error`.

5. **Stateful Resumable DAG Plans & Conflict Auto-Serialization (`H-100d`):**
   - **Canonical file normalization, capacity & opt-in conflict splitting (`validate_plan`, `harness/sandbox.py:5345-5416`):**
     Raises `MAX_PLAN_NODES` from `8` to `16`, updates `node_copy['files'] = validate_task(node_copy)['files']` for canonical symlink-resolved overlap detection, and adds `auto_serialize_conflicts: bool = False` (accepted on both `validate_plan` and `execute_plan`, plus `--auto-serialize` on `harness plan` in `harness/cli.py:402-420, 851-855`).
   - **Strict wave atomicity & contiguous-prefix `--resume` (`execute_plan`, `harness/sandbox.py:5418-5776`):**
     1. `_run_plan_node` (`sandbox.py:5588-5595`) forces `strategy='single', auto_escalate=False` and pops `'candidate_models'` on every serialized node so `run_task(..., _return_result=True)` never diverts into `int`-returning `run_best_of_2`, and passes `_defer_origin_commit=True` when `len(wave) > 1`.
     2. `_sync_plan_artifacts` (`sandbox.py:5473-5559`) and `_apply_staged_plan_artifacts` (`sandbox.py:5562-5577`) handle lossless `files.before.json` / `files.latest.json` `(target_path, raw_bytes_or_none)` entries (remapping `wt_files -> node_files` via `reconstruct_origin_task`, unlinking `target_path` when `raw_bytes_or_none is None`, and writing exact `bytes` via `write_bytes` without universal-newline munging or calling `git apply` on absolute-path `changes.patch`) for **both** `stage=True` and `stage=False` whenever snapshot files exist in `artifact_dir`, while retaining `str` / `patch` handling for mock unit-test `runner`s.
     3. At the wave barrier (`sandbox.py:5696-5712`), checks `bool(wave_conflicts)` alongside `status not in _PLAN_PASS_OR_REUSED` and aborts the wave **before** line `5714` (`_apply_staged_plan_artifacts`) touches `plan['directory']`.
     4. Writes `<state>/plans/<plan_id>.json` (`0o600`, created only when `state is not None or runner is execute`) strictly after a wave commits cleanly. On `execute_plan(..., resume=True, escalate_failed=False)` (`harness plan --resume [--escalate-failed]`): validates checkpointed waves `0..K` as a **contiguous prefix** where, for every file `f` touched in `0..K`, live `file_hashes([f])[f]` equals the **latest committed `post_hashes[f]` across `0..K`**, marking prefix nodes `status='reused_from_checkpoint'` (`cost=0.0, steps=0`). For every non-reused node, inspects prior runs of `node['task_id']` in `state` to settle unsettled runs via `settle_unsettled_run_for_operator` and, when `escalate_failed=True` and the latest prior run in `state` has `status == 'blocked'`, escalates `node['model']` with tier-clamped limits.

6. **Operator `harness doctor`, Herdr Mission Control & Ship Provenance (`H-100e`):**
   - **`harness doctor [--days 3] [--fix-unsettled] [--prune-worktrees] [--json]` (`run_doctor` in `harness/report.py` + `harness/cli.py`):**
     Reports Canary health, Rolling SLO (`window=25`) + daily pass/salvage/timeout trend, `ProviderHealthStore` sticky/degraded state + per-`(model, provider)` p50/p90/p99 & `>=60s` slow-stream table, unsettled runs (settled via `settle_unsettled_run_for_operator` with `--fix-unsettled`), and dead-PID orphaned `worktrees/<run_id>` (`--prune-worktrees`).
   - **Hardened `herdr_run_action` & CLI wiring (`harness/herdr.py:997-1126`, `harness/cli.py:603-610, 1114-1146`, `herdr-plugin.toml`):**
     - `herdr_run_action(action, run_id, *, state_dir, model=None, force=False)` validates `run_id` containment at entry (`not run_id or '/' in str(run_id) or '\\' in str(run_id) or str(run_id) in ('.', '..')` or `(state_path.resolve() / 'runs' / str(run_id)).resolve().parent != (state_path.resolve() / 'runs')` -> `{'status': 'error', 'action': action, 'reason': 'run_outside_journal'}`).
     - In `'revert'` and `'apply-patch'`, calls `revert_run_changes(run_dir, state=state_path, force=bool(force))` / `apply_run_changes(run_dir, state=state_path, force=bool(force))` inside `try ... except (GuardError, OSError, ValueError)` returning `{'status': 'error', 'action': action, 'reason': ...}` on error and `{'status': 'ok', 'action': action, 'run_id': str(run_id), ...}` on success.
     - In `_run_herdr_action` (`harness/cli.py:603-609`), forwards `**({'force': True} if getattr(args, 'force', False) else {})` so `--force` works on `revert`/`apply-patch` while keeping `tests/test_harness.py:9596-9609` mock `kwargs` unchanged when `--force` is false.
     - `herdr-plugin.toml` adds `[[panes]]` strictly for read-only `doctor`, and `[[actions]]` (`contexts = ["workspace"]`) for `doctor` and `resume-escalate`.
   - **`harness provenance [target | --plan <plan_id>] [--json]` (`format_run_provenance` in `harness/report.py`):**
     Verifies `status in _RESOLVED_STATUSES` (else exits `1` with `unverified_run_cannot_ship`) and emits changed file paths plus a Markdown/Git-trailer block ready for `ship_mr.py`.

---

## 2. Contracts & Runtime Boundaries

| File | Symbols Added / Updated | Physical, Security & Backward-Compatibility Invariants |
| :--- | :--- | :--- |
| `harness/sandbox.py` | `_python_has_pytest`, `stop_group`, `interruptions`, `MAX_PLAN_NODES`, `isolated_worktree`, `compile_task_spec`, `reconstruct_origin_task`, `revert_run_changes`, `apply_run_changes`, `resume_run`, `run_task`, `validate_plan`, `_sync_plan_artifacts`, `_apply_staged_plan_artifacts`, `execute_plan`, `main` | Preserves `.venv/bin/python*` leaf symlinks (`_canonical_exec_path`); `interruptions` short-circuits on non-main threads; anchors resumed runs to pre-chain baseline `v0` (`_baseline_files=v0, _seed_files=v1, _cas_hashes=...`) inside `run_task`'s `locks()`; wave barrier checks `wave_conflicts` before lossless `bytes`/`None` `_apply_staged_plan_artifacts`; contiguous-prefix `post_hashes` validation on `execute_plan(resume=True)` |
| `harness/proxy.py` | `_DEFAULT_*` & `PROVIDER_STREAM_DURATION_THRESHOLD_SECONDS`, `PROVIDER_MIN_STREAM_TOK_PER_SEC`, `PROVIDER_MAX_STREAM_SECONDS`, `_effective_*`, `_OpenRouterProxyHandler._forward` | Removes pre-stream `_record_healthy_sticky`; checks `harness.proxy.<CONST> != _DEFAULT_*` before `opencode_guard`; tightens Phase-B `sock.settimeout` + emits SSE JSON error frame on wall cap; tracks real-time delta chars + `/responses` `output_tokens` before slow-drip demotion |
| `harness/finops.py` | `resolved_cost`, `settle_unsettled_run_for_operator`, `_reconcile_locked`, `prior_cost` | Unsettled detection uses `prior_cost_unknown_reconcile_before_retry`; handles `session_id=None`, `observed_cost=None`, non-finished unexposed rows with initialized `cost`, and HTTP 200 unfinished generations under `allow_operator_cap_fallback=True`; `prior_cost` re-reads `result.json` from disk and falls back to raw `glob` |
| `harness/report.py` | `StateRunIndex`, `resolve_run_target`, `run_doctor`, `format_doctor_markdown`, `format_run_provenance`, `build_repo_memory_hint`, `compute_rolling_slo_health` | `PRAGMA busy_timeout=3000` before WAL/DDL; 16-field `os.lstat` (`result`, `recon`, `task`, `traces`) + 2s recency window + unconditional `ON CONFLICT DO UPDATE` under `BEGIN IMMEDIATE`; unified `resolve_run_target` avoids CWD name collisions and ephemeral/check-run shadowing |
| `harness/cli.py` | `quick`, `resume`, `revert`, `inspect`, `reconcile`, `diff`, `doctor`, `provenance`, `plan --resume --escalate-failed --auto-serialize`, `herdr action revert|apply-patch`, `_run_run`, `_run_herdr_action` | Conditional `force=True` forwarding preserves `tests/test_harness.py:9596-9609`; `_run_run` recognizes all `_RESOLVED_STATUSES` |
| `harness/herdr.py`, `herdr-plugin.toml` | `herdr_run_action`, Mission Control read-only `[[panes]]` & workspace `[[actions]]` | Enforces `run_outside_journal` path containment and structured error dicts; mutating `resume` placed strictly in `[[actions]]` |
| `tests/test_harness.py`, `tests/test_sandbox.py`, `tests/test_report.py`, `tests/test_finops.py` | `TestH100OperatorErgonomics` | Full offline unit, concurrency & wire coverage; `test_opencode_guard.py` & `test_opencode_reliability.py` pass unchanged |

---

## 3. Coverage & Non-Goals Matrix

| Problem Class | Handled Systemically | Intentionally Excluded (Why) |
| :--- | :--- | :--- |
| `Z.AI` slow-drip streams (`140-166s` single turn) & premature sticky pinning | Post-stream-only sticky pin + Phase-B wall-clock cap (`95s` + SSE error frame) + real-time delta `<8 tok/s` over `>60s` demotion (`H-100.0b`) | Transparent mid-SSE provider replay *after* HTTP 200 headers & tokens were already flushed to client |
| macOS Seatbelt `os.killpg` `PermissionError` & worker-thread `signal.signal` `ValueError` | `PermissionError` fallback in `stop_group` + main-thread guard in `interruptions` (`H-100.0a`) | Disabling `seatbelt-test.sb` during salvage validation (weakens sandbox confinement) |
| `/tmp/task_*.json` boilerplate, `.venv` symlink detachment & detached worktree `.venv` breakage | `compile_task_spec` (`_canonical_exec_path`) + `harness quick` + `.venv`-preserving `isolated_worktree.remap` (`H-100a`) | Relaxing raw `validate_task` to accept relative paths or bare `python3` (preserves `test_opencode_guard.py:118-124`) |
| Deadlocked retries (`prior_cost_unknown`), lost `worktree` partial edits, `v0` diff loss & rollback toil | `resolve_run_target` + `settle_unsettled_run_for_operator` + `v0`-anchored `harness resume` (`_baseline_files`, `_seed_files`, `_cas_hashes`) + CAS-guarded `revert_run_changes` / `apply_run_changes` (`H-100b`) | Silent auto-settlement of unknown `prior_cost` inside passive `run_task` (preserves `test_opencode_reliability.py:35-36`) |
| `1.47s` per-run APFS scan across `3,256+` `runs/*/result.json` | 4-file `os.lstat` + 2s dirty window + `BEGIN IMMEDIATE` WAL SQLite `StateRunIndex` (`<10 ms` warm lookup) (`H-100c`) | Replacing `result.json` / `billing-reconciliation.json` as authoritative FinOps source of truth |
| Re-running multi-wave DAGs after late-wave failure & non-atomic wave staging | `wave_conflicts` barrier + lossless `bytes`/`None` `_sync_plan_artifacts` & `_apply_staged_plan_artifacts` + contiguous-prefix `<state>/plans/<plan_id>.json` `--resume` + opt-in `--auto-serialize` (`H-100d`) | Changing default `validate_plan` overlap rejection when `auto_serialize_conflicts=False` (preserves `tests/test_harness.py:8050-8056`) |
| Blindness to sticky/degraded provider state & manual MR provenance | `harness doctor` + read-only Herdr `[[panes]]` / mutating `[[actions]]` + `harness provenance` (`H-100e`) | Auto-pushing git branches or opening MRs from inside `run_task` (preserves Architect review gate before `ship_mr.py`) |

---

## 4. Atomic Implementation MRs (Post-Approval Sequence)

1. **MR-1 (`H-100.0` — Wire, Seatbelt & Thread Reliability Fixes):** `stop_group` `PermissionError` fallback and `interruptions` main-thread guard in `harness/sandbox.py`; remove pre-stream sticky pin, add `_DEFAULT_*` dual-patch `_effective_*` helpers, Phase-B `sock.settimeout` + SSE error frame wall cap, and real-time delta slow-drip demotion in `harness/proxy.py`; regression tests in `tests/test_harness.py`.
2. **MR-2 (`H-100c` — Incremental `StateRunIndex` & Target Resolver):** `<state>/index.sqlite` (4-file `os.lstat` + 2s dirty window + `BEGIN IMMEDIATE`) + unified `resolve_run_target` in `harness/report.py`; wire `prior_cost` (with authoritative disk re-read and raw `glob` fallback), `build_repo_memory_hint`, `compute_rolling_slo_health`, `build_prior_attempt_feedback`, and `_concurrent_sibling_editable_files`; concurrency & tamper tests in `tests/test_report.py` and `tests/test_finops.py`.
3. **MR-3 (`H-100a` + `H-100b` — `quick`, `resume`, `revert`, `inspect`, `diff`):** `resolved_cost` & `settle_unsettled_run_for_operator` in `harness/finops.py`; `_canonical_exec_path`, `.venv`-safe `isolated_worktree`, `v0`-anchored `run_task` (`_baseline_files`, `_seed_files`, `_cas_hashes`), `compile_task_spec`, `reconstruct_origin_task`, `revert_run_changes`, `apply_run_changes`, and `resume_run` in `harness/sandbox.py`; CLI subcommands in `harness/cli.py` and `sandbox.py:main()`; offline e2e tests in `tests/test_sandbox.py`.
4. **MR-4 (`H-100d` + `H-100e` — Resumable DAG Plans, `doctor`, Herdr & `provenance`):** `wave_conflicts` barrier, `_defer_origin_commit`, lossless `_sync_plan_artifacts` & `_apply_staged_plan_artifacts`, contiguous-prefix `execute_plan(resume=True)`, `MAX_PLAN_NODES = 16`, and `auto_serialize_conflicts` in `harness/sandbox.py` + `harness/cli.py`; `run_doctor` and `format_run_provenance` in `harness/report.py`; `herdr_run_action` (`run_outside_journal` + `force`) + `herdr-plugin.toml` updates.
