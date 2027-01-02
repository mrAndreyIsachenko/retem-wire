"""Command-line entry points for the Harness toolkit.

Subcommands:
    preflight <file>...   Validate allowed-file syntax (exit 1 on errors).
    heal --directory <dir> -- <test_argv...>
                          Autonomous pytest failure healer.
    skeleton <file>...    Print line-threshold skeletons for the given files.
    bench-report          Render a Markdown benchmark comparison from two
                          JSON files of run records.
    stats [--state-dir] [--insights]
                          Summarize live state-directory runs as Markdown.
    replay                Run offline A/B replay simulation over episodes
                          or a state directory.
    trace [path]          Print a trace tree from traces.jsonl (or a run
                          directory containing it); defaults to the newest
                          state-dir run and syncs state traces to Phoenix
                          unless --no-sync is given.

The preflight/skeleton implementations live in sibling modules that are
loaded lazily, so this CLI imports cleanly even when those modules are not
present yet (e.g. partial checkouts of the toolkit).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

from harness.proxy import OPENROUTER_UPSTREAM, openrouter_proxy
from harness.report import (
    export_sml_dataset,
    format_benchmark_markdown,
    format_replay_markdown,
    format_state_insights_markdown,
    format_state_stats_markdown,
    simulate_replay,
)
from harness.report import backfill_repair_lessons, backfill_salvaged_runs
from harness.telemetry import (
    DEFAULT_PHOENIX_ENDPOINT,
    HarnessTracer,
    format_trace_tree,
    synthesize_spans_from_run_dir,
    sync_state_traces_to_phoenix,
)

__all__ = ["main"]

PREFLIGHT_MODULE_CANDIDATES = (
    "harness.preflight",
    "harness.precheck",
    "harness.checks",
    "harness.files",
    "harness.guards",
)
SKELETON_MODULE_CANDIDATES = (
    "harness.skeleton",
    "harness.skeletons",
    "harness.files",
    "harness.skeleton_builder",
    "harness.guards",
)


def _resolve_callable(attribute: str, module_candidates) -> object:
    """Return the named callable from the first candidate module providing it."""
    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        func = getattr(module, attribute, None)
        if callable(func):
            return func
    raise RuntimeError(
        f"could not locate {attribute!r}; tried modules: "
        + ", ".join(module_candidates)
    )


def _load_run_records(path: str, label: str) -> list:
    """Load a JSON list of run records; accept a top-level ``{"runs": [...]}``."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        payload = payload.get("runs")
    if not isinstance(payload, list):
        raise ValueError(f"{label} file {path!r} must contain a JSON list of run records")
    return payload


def _run_preflight(args: argparse.Namespace) -> int:
    try:
        check = _resolve_callable("check_allowed_files_syntax", PREFLIGHT_MODULE_CANDIDATES)
    except RuntimeError as exc:
        print(f"preflight: {exc}", file=sys.stderr)
        return 2

    errors = check(list(args.files))

    # Tolerate a plain boolean "all ok" return.
    if isinstance(errors, bool):
        if errors:
            return 0
        print("preflight: syntax check failed", file=sys.stderr)
        return 1

    errors = list(errors or [])
    for error in errors:
        if isinstance(error, (tuple, list)):
            print(": ".join(str(part) for part in error))
        else:
            print(error)
    return 1 if errors else 0


def _run_skeleton(args: argparse.Namespace) -> int:
    try:
        build = _resolve_callable("build_file_skeletons", SKELETON_MODULE_CANDIDATES)
    except RuntimeError as exc:
        print(f"skeleton: {exc}", file=sys.stderr)
        return 2

    output = build(list(args.files), line_threshold=args.threshold)
    if output is None:
        return 0
    if isinstance(output, str):
        print(output)
    else:
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
    return 0


def _run_bench_report(args: argparse.Namespace) -> int:
    try:
        baseline = _load_run_records(args.baseline, "baseline")
        guarded = _load_run_records(args.guarded, "guarded")
    except (OSError, ValueError) as exc:
        print(f"bench-report: {exc}", file=sys.stderr)
        return 2

    print(format_benchmark_markdown(baseline, guarded))
    return 0


def _load_trace_spans(path: str) -> list:
    """Load spans from a traces.jsonl file or a run directory containing one.

    Tolerates blank lines and unparseable lines in JSONL input, plus a
    top-level ``{"spans": [...]}`` JSON object (or a bare JSON list of spans).
    """
    trace_path = Path(path)
    if trace_path.is_dir():
        candidate = trace_path / "traces.jsonl"
        if not candidate.is_file():
            raise ValueError(f"run directory {path!r} does not contain traces.jsonl")
        trace_path = candidate

    text = trace_path.read_text(encoding="utf-8")
    stripped = text.strip()
    if stripped:
        try:
            payload = json.loads(stripped)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("spans"), list):
            return [span for span in payload["spans"] if isinstance(span, dict)]
        if isinstance(payload, list):
            return [span for span in payload if isinstance(span, dict)]

    spans = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            span = json.loads(line)
        except ValueError:
            continue
        if isinstance(span, dict):
            spans.append(span)
    return spans


def _run_stats(args: argparse.Namespace) -> int:
    days = getattr(args, "days", None)
    if getattr(args, "backfill_salvage", False):
        backfill_salvaged_runs(args.state_dir)
    if getattr(args, "backfill_lessons", False):
        added = backfill_repair_lessons(args.state_dir, dry_run=getattr(args, "dry_run", False))
        print(
            f"Backfilled repair lessons: {len(added)}"
            + (" (dry-run)" if getattr(args, "dry_run", False) else "")
        )
    print(format_state_stats_markdown(args.state_dir, days=days, by_tag=getattr(args, "by_tag", False)))
    if getattr(args, "insights", False):
        print("\n" + format_state_insights_markdown(args.state_dir, days=days))
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    target = args.input if args.input is not None else args.state_dir
    try:
        summary = simulate_replay(
            target,
            max_context_tokens=args.max_context_tokens,
            fallback_teacher_model=args.fallback_teacher_model,
            upstream_mode=args.upstream_mode,
        )
    except (OSError, ValueError) as exc:
        print(f"replay: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_replay_markdown(summary))
    return 0


def _run_trace(args: argparse.Namespace) -> int:
    if not args.no_sync:
        try:
            sync = sync_state_traces_to_phoenix(args.state_dir, endpoint=args.endpoint)
        except (OSError, ValueError) as exc:
            print(f"trace: phoenix sync failed: {exc}", file=sys.stderr)
            return 2
        print(
            f'[phoenix-sync] endpoint={sync["endpoint"]} reachable={sync["collector_reachable"]} '
            f'newly_synced={sync["newly_synced"]} already_synced={sync["already_synced"]} '
            f'pending={sync["pending_unsynced"]}'
        )
        if args.path is not None and not _flush_external_trace(args.path, args.state_dir, args.endpoint):
            print(f"trace: could not flush external trace {args.path!r} to Phoenix", file=sys.stderr)

    path = args.path
    if path is None:
        newest = _newest_state_run(args.state_dir)
        if newest is None:
            print("trace: no run with traces.jsonl or result.json found under "
                  f"{Path(args.state_dir) / 'runs'}", file=sys.stderr)
            return 2
        path = str(newest)

    trace_path = Path(path)
    try:
        if trace_path.is_dir():
            spans = synthesize_spans_from_run_dir(trace_path)
        else:
            spans = _load_trace_spans(str(trace_path))
    except (OSError, ValueError) as exc:
        print(f"trace: {exc}", file=sys.stderr)
        return 2

    print(format_trace_tree(spans))
    return 0


def _newest_state_run(state_dir: str) -> Path | None:
    """Most recent run directory under ``state_dir``/runs with trace inputs."""
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        return None
    candidates = [
        entry for entry in runs_dir.iterdir()
        if entry.is_dir()
        and ((entry / "traces.jsonl").is_file() or (entry / "result.json").is_file())
    ]

    def _mtime(entry: Path) -> float:
        try:
            return entry.stat().st_mtime
        except OSError:
            return 0.0

    return max(candidates, key=_mtime, default=None)


def _flush_external_trace(path: str, state_dir: str, endpoint: str | None) -> bool:
    """Flush a trace outside ``state_dir`` to Phoenix; True when inside or synced."""
    try:
        trace_path = Path(path).resolve()
        state_root = Path(state_dir).resolve()
    except OSError:
        return False
    if trace_path == state_root or state_root in trace_path.parents:
        return True  # already covered by the state-dir sync pass
    if trace_path.is_dir():
        spans = synthesize_spans_from_run_dir(trace_path)
    else:
        spans = _load_trace_spans(str(trace_path))
    if not spans:
        return False
    target = (endpoint
              or os.environ.get("PHOENIX_COLLECTOR_ENDPOINT")
              or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
              or DEFAULT_PHOENIX_ENDPOINT)
    tracer = HarnessTracer(otlp_endpoint=target)
    tracer.spans = list(spans)
    return tracer.flush_otlp(endpoint=target)


def _run_serve(args: argparse.Namespace) -> int:
    proxy_ref: list = [None]

    def _gate() -> str | None:
        if args.max_steps is not None and proxy_ref[0] is not None:
            if getattr(proxy_ref[0], "_turn_count", 0) >= args.max_steps:
                return "step_limit"
        return None

    with openrouter_proxy(
        _gate,
        upstream_url=args.upstream_url,
        default_model=args.default_model,
        allowed_files=args.allowed_file or None,
        host=args.host,
        port=args.port,
        upstream_mode=args.upstream_mode,
        fallback_teacher_model=args.fallback_teacher_model,
        allowed_models=args.allowed_models,
        enforce_egress_guard=args.enforce_egress_guard,
        enforce_readonly_sql=args.enforce_readonly_sql,
        max_context_tokens=args.max_context_tokens,
        sml_results_dir=args.sml_results_dir,
        max_steps=getattr(args, 'max_steps', None),
        max_think_tokens=args.max_think_tokens,
    ) as proxy:
        proxy_ref[0] = proxy
        info = {"base_url": proxy.base_url, "upstream_url": args.upstream_url}
        payload = json.dumps(info)
        print(payload, flush=True)
        if args.print_url_file:
            url_path = Path(args.print_url_file)
            url_path.parent.mkdir(parents=True, exist_ok=True)
            url_path.write_text(payload + "\n", encoding="utf-8")
        if args.duration_seconds is not None:
            proxy.stop_event.wait(timeout=max(0.0, float(args.duration_seconds)))
        else:
            try:
                while not proxy.stop_event.wait(timeout=0.5):
                    pass
            except KeyboardInterrupt:
                pass
    return 0


def _run_run(args: argparse.Namespace) -> int:
    from harness.sandbox import STATE as DEFAULT_SANDBOX_STATE, run_best_of_2, run_task

    state_dir = args.state_dir or os.environ.get("HARNESS_STATE_DIR") or DEFAULT_SANDBOX_STATE
    if getattr(args, "best_of_2", False) and not args.check:
        return int(run_best_of_2(
            args.task_manifest,
            state=state_dir,
            upstream_url=args.upstream_url,
        ))
    result = run_task(
        args.task_manifest,
        state=state_dir,
        check=args.check,
        upstream_url=args.upstream_url,
    )
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        status = result.get("status")
        return 0 if status in (
            "passed",
            "validated",
            "succeeded",
            "validation_passed_review_required",
            "patch_ready_review_required",
            "configuration_verified_no_model_call",
        ) else 1
    return int(result)


def _run_heal(args: argparse.Namespace) -> int:
    from harness.sandbox import DEFAULT_MODEL, heal_directory

    test_argv = list(args.test_argv or [])
    if test_argv and test_argv[0] == '--':
        test_argv = test_argv[1:]
    if not test_argv:
        print(json.dumps({'status': 'error', 'reason': 'test_argv_required'}))
        return 2
    result = heal_directory(
        args.directory,
        test_argv,
        dry_run=args.dry_run,
        edit_tests=args.edit_tests,
        model=args.model or DEFAULT_MODEL,
        worktree=args.worktree,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get('status') in (
        'already_passing',
        'task_synthesized',
        'validation_passed_review_required',
        'patch_ready_review_required',
        'passed',
        'validated',
    ) else 1


def _run_plan(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import execute_plan, validate_plan

    import inspect

    try:
        raw_plan = json.loads(Path(args.plan_manifest).read_text())
        if args.validate_only:
            try:
                plan = validate_plan(
                    raw_plan,
                    auto_serialize_conflicts=bool(getattr(args, "auto_serialize", False)),
                )
            except TypeError:
                plan = validate_plan(raw_plan)
            print(json.dumps({
                'plan_id': plan['plan_id'],
                'status': 'validated',
                'waves': [[n['task_id'] for n in w] for w in plan['waves']],
                'max_parallel': plan['max_parallel'],
            }, indent=2, sort_keys=True))
            return 0
        exec_kwargs = {
            "resume": bool(getattr(args, "resume", False)),
            "escalate_failed": bool(getattr(args, "escalate_failed", False)),
            "auto_serialize_conflicts": bool(getattr(args, "auto_serialize", False)),
        }
        allowed = set(inspect.signature(execute_plan).parameters)
        result = execute_plan(
            raw_plan,
            state=Path(args.state_dir) if args.state_dir else None,
            **{k: v for k, v in exec_kwargs.items() if k in allowed},
        )
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get('status') == 'succeeded' else 1
    except (GuardError, OSError, ValueError) as exc:
        print(json.dumps({
            'status': 'blocked',
            'reason': str(exc) if isinstance(exc, GuardError) else type(exc).__name__,
        }))
        return 1


def _run_quick(args: argparse.Namespace) -> int:
    from harness.sandbox import compile_task_spec, run_task

    state_dir = args.state_dir or os.environ.get("HARNESS_STATE_DIR")
    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()
    if prompt is None and args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt:
        print(json.dumps({"status": "error", "reason": "prompt_required"}))
        return 2
    spec = compile_task_spec(
        directory=args.directory,
        files=list(args.files),
        read_only_files=list(args.read_only or []),
        test_targets=list(args.test or []),
        prompt=prompt,
        task_id=args.task_id,
        model=args.model,
        worktree=bool(args.worktree),
        escalate=bool(args.escalate),
        state=state_dir,
        persist=True,
    )
    task_id = spec.get("task_id") if isinstance(spec, dict) else getattr(spec, "task_id", None)
    from harness.sandbox import STATE as DEFAULT_SANDBOX_STATE
    base = Path(state_dir) if state_dir else Path(DEFAULT_SANDBOX_STATE)
    manifests = base / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests / ("%s.json" % task_id)
    payload = spec if isinstance(spec, dict) else getattr(spec, "to_dict", lambda: dict(spec))()
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.check:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0
    result = run_task(manifest_path, state=str(state_dir) if state_dir else None,
                      upstream_url=getattr(args, "upstream_url", None))
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        status = result.get("status")
        return 0 if status in (
            "passed",
            "validated",
            "succeeded",
            "validation_passed_review_required",
            "patch_ready_review_required",
            "configuration_verified_no_model_call",
        ) else 1
    return int(result)


def _run_resume(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import resume_run

    try:
        res = resume_run(
            args.target,
            state=args.state_dir,
            escalate=bool(args.escalate),
            model=args.model,
            mode_from=args.mode_from,
            extra_steps=args.extra_steps,
            extra_timeout=args.extra_timeout,
            prompt_note=args.note,
            force=bool(args.force),
            upstream_url=args.upstream_url,
        )
    except GuardError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 1
    print(json.dumps(res, indent=2, sort_keys=True, default=str))
    return 0 if res.get("status") in (
        "validation_passed_review_required",
        "patch_ready_review_required",
        "succeeded",
    ) else 1


def _run_revert(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import revert_run_changes

    try:
        res = revert_run_changes(args.target, state=args.state_dir, force=bool(args.force))
    except GuardError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 1
    print(json.dumps(res, indent=2, sort_keys=True, default=str))
    return 0


def _run_inspect(args: argparse.Namespace) -> int:
    from harness.sandbox import resolve_run_target

    run_dir = resolve_run_target(args.state_dir, args.target)
    run_id = run_dir.name
    res_path = run_dir / "result.json"
    result: dict = {}
    if res_path.is_file():
        try:
            result = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = {}
    test_log = run_dir / "test.log"
    compact_failure = None
    if test_log.is_file():
        try:
            lines = test_log.read_text(encoding="utf-8", errors="replace").splitlines()
            err_lines = [ln for ln in lines if ln.lstrip().startswith("E ")]
            if err_lines:
                compact_failure = "\n".join(err_lines[-10:])
        except OSError:
            compact_failure = None
    summary = {
        "run_id": run_id,
        "task_id": result.get("task_id"),
        "status": result.get("status"),
        "reason": result.get("reason"),
        "model": result.get("model"),
        "steps": result.get("steps"),
        "duration_seconds": result.get("duration_seconds") or result.get("duration"),
        "cost": result.get("cost"),
        "observed_cost": result.get("observed_cost"),
        "billing": result.get("billing"),
        "changed_files": result.get("changed_files"),
        "compact_test_failure": compact_failure,
        "next_command": "harness resume %s --escalate" % run_id
        if result.get("status") in ("failed", "blocked", "validation_failed")
        else "harness diff %s --apply" % run_id,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def _run_reconcile(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import reconcile_run, resolve_run_target, settle_unsettled_run_for_operator

    run_dir = resolve_run_target(args.state_dir, args.target)
    try:
        if args.settle_unexposed:
            res = settle_unsettled_run_for_operator(
                run_dir,
                verified_by=args.verified_by,
                mapping_source=args.reason,
                state=args.state_dir,
            )
        else:
            if not args.evidence:
                print(json.dumps({"status": "error", "reason": "evidence_required"}))
                return 2
            res = reconcile_run(run_dir, json.loads(args.evidence.read_text()), state=args.state_dir)
    except (GuardError, OSError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 1
    print(json.dumps(res, indent=2, sort_keys=True, default=str))
    return 0 if res.get("status") != "error" else 1


def _run_diff(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import apply_run_changes, resolve_run_target
    from harness.tui import render_color_diff

    if args.apply:
        try:
            res = apply_run_changes(args.target, state=args.state_dir, force=bool(args.force))
        except GuardError as exc:
            print(json.dumps({"status": "blocked", "reason": str(exc)}))
            return 1
        print(json.dumps(res, indent=2, sort_keys=True, default=str))
        return 0
    run_dir = resolve_run_target(args.state_dir, args.target)
    patch_path = run_dir / "changes.patch"
    patch_txt = patch_path.read_text(encoding="utf-8") if patch_path.is_file() else ""
    render_color_diff(patch_txt)
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    from harness.report import format_doctor_markdown, run_doctor
    from harness.tui import (
        collect_recent_runs,
        effective_interactive,
        render_cockpit_tables,
        render_harness_report_html,
    )

    data = run_doctor(
        state_dir=args.state_dir,
        days=args.days,
        fix_unsettled=bool(args.fix_unsettled),
        prune_worktrees=bool(args.prune_worktrees),
    )
    if getattr(args, "report_html", None):
        recent = collect_recent_runs(args.state_dir, limit=12)
        Path(args.report_html).write_text(
            render_harness_report_html(data, recent),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True, default=str))
    elif effective_interactive(
        non_interactive=bool(getattr(args, "non_interactive", False)),
        yes=bool(getattr(args, "yes", False)),
        json_output=bool(args.json),
    ):
        recent = collect_recent_runs(args.state_dir, limit=8)
        render_cockpit_tables(data, recent)
    else:
        print(format_doctor_markdown(data))
    return 0


def gc_state_dir(
    state_dir: Path | str,
    *,
    lock_age_hours: float = 6.0,
    dry_run: bool = False,
) -> dict[str, int | bool]:
    """Safely unlink unheld stale lockfiles in ``<state_dir>/locks``."""
    import fcntl

    root = Path(state_dir).expanduser().resolve()
    locks_dir = root / "locks"
    cutoff = time.time() - max(0.0, float(lock_age_hours)) * 3600.0
    scanned = removed = active = recent = 0
    if locks_dir.is_dir():
        for p in sorted(locks_dir.glob("*.lock")):
            scanned += 1
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime > cutoff:
                recent += 1
                continue
            fd = -1
            try:
                fd = os.open(p, os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active += 1
                    continue
                if not dry_run:
                    p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                continue
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    return {
        "dry_run": bool(dry_run),
        "locks_scanned": scanned,
        "locks_removed": removed,
        "locks_active": active,
        "locks_recent_kept": recent,
    }


def _run_gc(args: argparse.Namespace) -> int:
    summary = gc_state_dir(
        args.state_dir,
        lock_age_hours=args.lock_age_hours,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        mode = " (dry-run)" if summary["dry_run"] else ""
        print(
            f"retem gc{mode}: removed {summary['locks_removed']}/{summary['locks_scanned']} "
            f"stale locks (active={summary['locks_active']}, recent_kept={summary['locks_recent_kept']})"
        )
    return 0


def _run_tui(args: argparse.Namespace) -> int:
    from harness.report import run_doctor
    from harness.tui import (
        collect_recent_runs,
        effective_interactive,
        render_cockpit_tables,
        render_harness_report_html,
        run_interactive_cockpit,
    )

    if args.json:
        doc = run_doctor(state_dir=args.state_dir, days=args.days)
        runs = collect_recent_runs(args.state_dir, limit=args.limit)
        if args.report_html:
            Path(args.report_html).write_text(
                render_harness_report_html(doc, runs),
                encoding="utf-8",
            )
        print(json.dumps({"doctor": doc, "recent_runs": runs}, indent=2, sort_keys=True, default=str))
        return 0
    if not effective_interactive(
        non_interactive=bool(args.non_interactive),
        yes=bool(args.yes),
        json_output=bool(args.json),
    ):
        doc = run_doctor(state_dir=args.state_dir, days=args.days)
        runs = collect_recent_runs(args.state_dir, limit=args.limit)
        if args.report_html:
            Path(args.report_html).write_text(
                render_harness_report_html(doc, runs),
                encoding="utf-8",
            )
        render_cockpit_tables(doc, runs)
        return 0
    run_interactive_cockpit(
        args.state_dir,
        days=args.days,
        limit=args.limit,
        report_html_path=args.report_html,
    )
    return 0


def _run_provenance(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.report import format_run_provenance

    try:
        text = format_run_provenance(
            args.state_dir,
            args.target,
            plan_id=args.plan_id,
            as_json=args.json,
        )
    except GuardError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 1
    print(text)
    return 0


def _run_rollout(args: argparse.Namespace) -> int:
    from harness.proxy import GuardError
    from harness.sandbox import STATE as DEFAULT_SANDBOX_STATE, run_group_rollout

    state_dir = args.state_dir or os.environ.get("HARNESS_STATE_DIR") or DEFAULT_SANDBOX_STATE
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        task = json.loads(Path(args.task_manifest).read_text(encoding="utf-8"))
        summary = run_group_rollout(
            task,
            group_size=args.group_size,
            models=models,
            state_dir=state_dir,
        )
    except (GuardError, OSError, ValueError) as exc:
        print(json.dumps({
            "status": "blocked",
            "reason": str(exc) if isinstance(exc, GuardError) else type(exc).__name__,
        }))
        return 1
    rendered = json.dumps(summary, indent=2, sort_keys=True, default=str)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if summary.get("pass_count", 0) > 0 else 1


def _run_export_dataset(args: argparse.Namespace) -> int:
    records = export_sml_dataset(
        args.state_dir,
        output_path=args.output,
        mode=args.mode,
        clean_only=args.clean_only,
        max_steps=args.max_steps,
    )
    if args.output is None:
        for record in records:
            print(json.dumps(record, ensure_ascii=False))
    return 0


def _pod_module():
    """Lazily import ``harness.pod`` so the CLI stays importable without it."""
    return importlib.import_module("harness.pod")


def _parse_paths(raw: str | None) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in (raw or "").split(",") if part.strip())
    return parts or ("results", "releases")


def _run_pod_preflight(args: argparse.Namespace) -> int:
    pod = _pod_module()
    profile = getattr(args, "sub_profile", None) or getattr(args, "profile", None) or "gpu-foundry"
    kwargs = {"profile": profile} if profile != "gpu-foundry" else {}
    return pod.preflight(args.host, args.workdir,
                         min_free_vram_mib=args.min_free_vram_mib,
                         min_free_ram_mib=args.min_free_ram_mib,
                         **kwargs)


def _run_pod_sync(args: argparse.Namespace) -> int:
    pod = _pod_module()
    return pod.sync_pods(
        args.host,
        args.remote_dir,
        args.local_dir,
        _parse_paths(args.paths),
        daemon=args.daemon,
        stop=args.stop,
        once=args.once,
        interval=args.interval,
        _daemon_loop=args._daemon_loop,
    )


def _run_pod_launch(args: argparse.Namespace) -> int:
    pod = _pod_module()
    worker = list(args.worker_cmd or [])
    if worker and worker[0] == "--":
        worker = worker[1:]
    profile = getattr(args, "sub_profile", None) or getattr(args, "profile", None) or "gpu-foundry"
    kwargs = {"profile": profile} if profile != "gpu-foundry" else {}
    if getattr(args, "max_log_silence_sec", 900) != 900:
        kwargs["max_log_silence_sec"] = args.max_log_silence_sec
    return pod.launch(
        args.host,
        args.workdir,
        args.session,
        worker,
        **kwargs,
        stagger_vram_mib=args.stagger_vram_mib,
        on_checkpoint=args.on_checkpoint,
        max_retries=args.max_retries,
        stall_timeout_sec=args.stall_timeout_sec,
        grace_on_error_sec=args.grace_on_error_sec,
    )


def _run_pod_wait(args: argparse.Namespace) -> int:
    pod = _pod_module()
    profile = getattr(args, "sub_profile", None) or getattr(args, "profile", None) or "gpu-foundry"
    kwargs = {"profile": profile} if profile != "gpu-foundry" else {}
    return pod.wait(
        args.host,
        args.workdir,
        **kwargs,
        max_wait_sec=args.max_wait_sec,
        poll_interval_sec=args.poll_interval_sec,
        local_dir=args.local_dir,
        max_idle_gpu_sec=args.max_idle_gpu_sec,
        min_gpu_util=args.min_gpu_util,
        session=args.session,
        stop_sync_daemon=args.stop_sync_daemon,
        abort_on_timeout=args.abort_on_timeout,
        on_finish_cmd=args.on_finish_cmd,
    )


def _run_pod_logs(args: argparse.Namespace) -> int:
    pod = _pod_module()
    return pod.logs(
        args.host,
        args.workdir,
        lines=args.lines,
        follow=args.follow,
    )


def _herdr_module():
    """Lazily import ``harness.herdr`` so the CLI stays importable without it."""
    return importlib.import_module("harness.herdr")


def _run_herdr_status(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    payload = {
        "active": herdr.is_herdr_active(),
        "herdr_bin": herdr.herdr_bin(),
        "pane_id": os.environ.get("HERDR_PANE_ID"),
        "workspace_id": os.environ.get("HERDR_WORKSPACE_ID"),
        "tab_id": os.environ.get("HERDR_TAB_ID"),
        "socket_path": os.environ.get("HERDR_SOCKET_PATH"),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


def _run_herdr_report(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    optional = {
        "model": args.model,
        "step": args.step,
        "max_steps": args.max_steps,
        "cost": args.cost,
        "budget": args.budget,
        "guard_hits": args.guard_hits,
        "reason": args.reason,
        "phase": args.phase,
    }
    kwargs = {key: value for key, value in optional.items() if value is not None}
    summary = herdr.report_herdr_task(
        args.task_id, args.state, force_osc=args.force_osc, **kwargs)
    print(json.dumps(summary, sort_keys=True, default=str))
    return 0


def _run_herdr_release(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    herdr.release_herdr_agent(force_osc=args.force_osc)
    print(json.dumps({"released": True}))
    return 0


def _run_herdr_dashboard_json(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    payload = herdr.build_herdr_dashboard_data(
        args.state_dir, run_id=args.run_id, limit=args.limit,
        days=args.days, project=args.project)
    print(json.dumps(payload, sort_keys=True, default=str))
    return 0


def _run_herdr_action(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    result = herdr.herdr_run_action(
        args.herdr_action, args.run_id, state_dir=args.state_dir,
        model=getattr(args, 'model', None),
        **({'force': True} if getattr(args, 'force', False) else {}))
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get('status') == 'ok' else 1


def _run_herdr_ui(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    summary = herdr.open_herdr_ui(direction=args.direction)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary.get("status") == "opened" else 1


def _run_herdr_spawn(args: argparse.Namespace) -> int:
    herdr = _herdr_module()
    cmd = list(args.command_argv or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    result = herdr.spawn_herdr_pane(
        cmd, title=args.title, direction=args.direction, cwd=args.cwd,
        focus=args.focus)
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get("status") == "spawned" else 1


def _run_canary(args: argparse.Namespace) -> int:
    from harness.sandbox import run_opencode_canary

    try:
        res = run_opencode_canary(state=args.state_dir)
    except OSError as exc:
        print(f"canary: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True, default=str))
    else:
        status = "OK" if res.get("ok") else "FAILED"
        hb = res.get("heartbeat") or {}
        print(f"canary: {status}"
              + (f" (reason={res['reason']})" if not res.get("ok") and res.get("reason") else ""))
        print(f"  cli_version: {res.get('cli_version') or 'unknown'}")
        print(f"  plugin_hash: {res.get('plugin_hash')}")
        print(f"  write_hook_calls: {hb.get('write_hook_calls', 0)}")
        print(f"  syntax_hook_verified: {bool(res.get('syntax_hook_verified'))}")
    return 0 if res.get("ok") else 1


def _build_parser() -> argparse.ArgumentParser:
    default_state_dir = os.environ.get(
        "HARNESS_STATE_DIR",
        str(Path.home() / ".local/share/agent-harness/state"),
    )
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Harness toolkit: file preflight, skeletons, benchmark reports.",
        epilog="Part of the Sator Square CLI suite: meter-scan · retem-wire · tenet-lab · ereme-box · edere-eval",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    preflight = subparsers.add_parser("preflight", help="check allowed-file syntax")
    preflight.add_argument("files", nargs="+", metavar="file", help="files to validate")
    preflight.set_defaults(handler=_run_preflight)

    skeleton = subparsers.add_parser("skeleton", help="print file skeletons")
    skeleton.add_argument("files", nargs="+", metavar="file", help="files to summarize")
    skeleton.add_argument(
        "--threshold",
        type=int,
        default=250,
        help="line threshold above which a file is skeletonized (default: 250)",
    )
    skeleton.set_defaults(handler=_run_skeleton)

    bench_report = subparsers.add_parser("bench-report", help="render a Markdown benchmark comparison")
    bench_report.add_argument("--baseline", required=True, help="JSON file with baseline run records")
    bench_report.add_argument("--guarded", required=True, help="JSON file with guarded run records")
    bench_report.set_defaults(handler=_run_bench_report)

    stats = subparsers.add_parser("stats", help="summarize live state-directory runs as Markdown")
    stats.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)",
    )
    stats.add_argument(
        "--days",
        type=int,
        default=None,
        help="only include runs from the last N days",
    )
    stats.add_argument(
        "--by-tag",
        action="store_true",
        help="group run metrics and OpenRouter FinOps spend by tag instead of model",
    )
    stats.add_argument(
        "--insights",
        action="store_true",
        help="also print task-funnel, blocked-reason and tool-error insights",
    )
    stats.add_argument(
        "--backfill-salvage",
        action="store_true",
        help="retroactively salvage blocked runs whose test passed (H-57) before reporting",
    )
    stats.add_argument(
        "--backfill-lessons",
        action="store_true",
        help="retroactively backfill repair lessons from micro_repair runs (H-82) before reporting",
    )
    stats.add_argument(
        "--dry-run",
        action="store_true",
        help="preview backfill without modifying state files",
    )
    stats.set_defaults(handler=_run_stats)

    trace = subparsers.add_parser(
        "trace",
        help="print a trace tree from traces.jsonl (default: newest state-dir run)",
    )
    trace.add_argument(
        "path",
        nargs="?",
        default=None,
        metavar="path",
        help="traces.jsonl file or run directory (default: newest run in --state-dir)",
    )
    trace.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)",
    )
    trace.add_argument(
        "--endpoint",
        default=None,
        help="OTLP/Phoenix collector endpoint (default: env vars or built-in Phoenix default)",
    )
    trace.add_argument(
        "--no-sync",
        action="store_true",
        help="skip syncing state traces to Phoenix",
    )
    trace.set_defaults(handler=_run_trace)

    serve = subparsers.add_parser("serve", help="run standalone OpenRouter/vLLM guard proxy")
    serve.add_argument("--host", default="127.0.0.1", help="bind host (default: %(default)s)")
    serve.add_argument("--port", type=int, default=0, help="bind port (default: 0)")
    serve.add_argument(
        "--upstream-url",
        default=OPENROUTER_UPSTREAM,
        help="upstream LLM API base URL (default: %(default)s)",
    )
    serve.add_argument("--default-model", default=None, help="fallback model ID")
    serve.add_argument(
        "--upstream-mode",
        choices=("openrouter", "vllm", "sglang", "llamacpp", "openai"),
        default="openrouter",
        help="upstream routing mode (default: %(default)s)",
    )
    serve.add_argument(
        "--max-think-tokens",
        type=int,
        default=None,
        help="optional cap on reasoning/ thinking tokens per turn (trips live SSE overthink circuit-breaker; 0 disables thinking)",
    )
    serve.add_argument(
        "--fallback-teacher-model",
        default=None,
        help="fallback teacher model ID for non-OpenRouter upstreams",
    )
    serve.add_argument(
        "--allowed-model",
        dest="allowed_models",
        action="append",
        default=None,
        help="allowed model ID (repeatable)",
    )
    serve.add_argument(
        "--enforce-egress-guard",
        action="store_true",
        help="enforce egress payload guard on dispatched requests",
    )
    serve.add_argument(
        "--enforce-readonly-sql",
        action="store_true",
        help="enforce read-only SQL guard on tool calls",
    )
    serve.add_argument(
        "--allowed-file",
        action="append",
        default=[],
        help="allowed file path for AST preflight (repeatable)",
    )
    serve.add_argument("--max-cost-usd", type=float, default=None, help="optional max cost budget in USD")
    serve.add_argument("--max-steps", type=int, default=None, help="optional max turn count")
    serve.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="optional max context token budget",
    )
    serve.add_argument(
        "--sml-results-dir",
        default=None,
        help="optional directory to flush per-task SML cost.json manifests",
    )
    serve.add_argument("--print-url-file", default=None, help="optional path to write base_url JSON")
    serve.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="optional bounded run duration in seconds",
    )
    serve.set_defaults(handler=_run_serve)

    run = subparsers.add_parser("run", help="run or validate a sandboxed task manifest")
    run.add_argument("task_manifest", help="path to JSON task manifest")
    run.add_argument("--check", action="store_true", help="validate task manifest without executing")
    run.add_argument("--best-of-2", action="store_true", help="run with best_of_2 auto-escalation strategy")
    run.add_argument("--upstream-url", default=None, help="optional upstream LLM API base URL")
    run.add_argument("--state-dir", default=None, help="optional state directory override")
    run.set_defaults(handler=_run_run)

    rollout = subparsers.add_parser(
        "rollout",
        help="run a group of independent rollouts on a task for GRPO and rejection sampling",
    )
    rollout.add_argument("task_manifest", help="path to JSON task manifest")
    rollout.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="number of rollouts per group (1..16, default: %(default)s)",
    )
    rollout.add_argument(
        "--models",
        default=None,
        help="comma-separated list of model IDs to cycle across rollouts",
    )
    rollout.add_argument("--state-dir", default=None, help="optional state directory override")
    rollout.add_argument(
        "--output",
        default=None,
        help="optional JSON output path (default: print summary to stdout)",
    )
    rollout.set_defaults(handler=_run_rollout)

    heal = subparsers.add_parser("heal", help="autonomous pytest failure healer")
    heal.add_argument("--directory", required=True, help="directory to heal")
    heal.add_argument("--dry-run", action="store_true", help="synthesize without applying edits")
    heal.add_argument("--edit-tests", action="store_true", help="allow editing test files")
    heal.add_argument("--worktree", action="store_true", help="isolate edits in a transactional git worktree")
    heal.add_argument("--model", default=None, help="model ID override (default: sandbox DEFAULT_MODEL)")
    heal.add_argument("test_argv", nargs=argparse.REMAINDER, metavar="-- <test_argv...>")
    heal.set_defaults(handler=_run_heal)

    plan_cmd = subparsers.add_parser('plan', help='execute a parallel worktree DAG plan manifest')
    plan_cmd.add_argument('plan_manifest', help='path to JSON plan manifest')
    plan_cmd.add_argument('--validate-only', action='store_true', help='validate plan DAG without executing')
    plan_cmd.add_argument('--state-dir', default=None, help='optional state directory override')
    plan_cmd.add_argument('--resume', action='store_true', help='resume already-started plan tasks instead of failing')
    plan_cmd.add_argument('--escalate-failed', action='store_true', help='escalate failed plan tasks with a stronger model')
    plan_cmd.add_argument('--auto-serialize', action='store_true', help='auto-serialize conflicting waves instead of rejecting')
    plan_cmd.set_defaults(handler=_run_plan)

    replay = subparsers.add_parser(
        "replay",
        help="run offline A/B replay simulation over episodes or a state directory",
    )
    replay.add_argument(
        "--input",
        default=None,
        help="optional path to JSON/JSONL file of episodes or state dir (default: --state-dir)",
    )
    replay.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ when --input is omitted (default: %(default)s)",
    )
    replay.add_argument(
        "--max-context-tokens",
        type=int,
        default=6000,
        help="context token budget for compaction (default: %(default)s)",
    )
    replay.add_argument(
        "--fallback-teacher-model",
        default=None,
        help="optional fallback teacher model ID for escalation simulation",
    )
    replay.add_argument(
        "--upstream-mode",
        default="openrouter",
        help="upstream routing mode (default: %(default)s)",
    )
    replay.add_argument(
        "--json",
        action="store_true",
        help="print raw JSON instead of Markdown",
    )
    replay.set_defaults(handler=_run_replay)

    export_dataset = subparsers.add_parser(
        "export-dataset",
        help="export SFT/DPO fine-tuning records from a state directory",
    )
    export_dataset.add_argument(
        "--state-dir",
        required=True,
        help="state directory containing runs/",
    )
    export_dataset.add_argument(
        "--mode",
        choices=("sft", "dpo", "sft-chat", "grpo", "probes", "repair-sft"),
        default="sft",
        help="dataset export mode (default: %(default)s)",
    )
    export_dataset.add_argument(
        "--output",
        default=None,
        help="optional JSONL output path (default: print records to stdout)",
    )
    export_dataset.add_argument(
        "--clean-only",
        action="store_true",
        help="exclude runs with micro-repair, salvage, or guard-intervention markers",
    )
    export_dataset.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="keep only runs with a positive step count at or below this cap",
    )
    export_dataset.set_defaults(handler=_run_export_dataset)

    pod = subparsers.add_parser("pod", help="cloud GPU pod orchestration over SSH")
    pod.add_argument(
        "--profile", choices=("gpu-foundry", "cpu-bounty"), default="gpu-foundry",
        help="pod profile (default: %(default)s)",
    )
    pod_sub = pod.add_subparsers(dest="pod_command", metavar="pod_command")

    pod_preflight = pod_sub.add_parser("preflight", help="check GPU/VRAM/disk/HF_TOKEN on a pod")
    pod_preflight.add_argument("--host", required=True, help="ssh target (user@host)")
    pod_preflight.add_argument("--workdir", required=True, help="remote working directory")
    pod_preflight.add_argument(
        "--min-free-vram-mib", type=int, default=6144,
        help="minimum free VRAM per GPU in MiB (default: %(default)s)",
    )
    pod_preflight.add_argument(
        "--min-free-ram-mib", type=int, default=8192,
        help="minimum MemAvailable system RAM in MiB (default: %(default)s)",
    )
    pod_preflight.add_argument(
        "--profile", dest="sub_profile", choices=("gpu-foundry", "cpu-bounty"), default=None,
        help="pod profile (default: gpu-foundry)",
    )
    pod_preflight.set_defaults(handler=_run_pod_preflight)

    pod_sync = pod_sub.add_parser("sync", help="rsync results/releases from the pod")
    pod_sync.add_argument("--host", required=True, help="ssh target (user@host)")
    pod_sync.add_argument("--remote-dir", required=True, help="remote source directory")
    pod_sync.add_argument("--local-dir", required=True, help="local destination directory")
    pod_sync.add_argument(
        "--paths", default="results,releases",
        help="comma-separated subdirectories to pull (default: %(default)s)",
    )
    sync_mode = pod_sync.add_mutually_exclusive_group()
    sync_mode.add_argument("--daemon", action="store_true", help="run a detached sync daemon")
    sync_mode.add_argument("--stop", action="store_true", help="stop the daemon and sync once")
    sync_mode.add_argument("--once", action="store_true", help="run a single sync pass")
    pod_sync.add_argument(
        "--interval", type=int, default=60,
        help="daemon poll interval in seconds (default: %(default)s)",
    )
    pod_sync.add_argument("--_daemon-loop", dest="_daemon_loop", action="store_true",
                          help=argparse.SUPPRESS)
    pod_sync.set_defaults(handler=_run_pod_sync)

    pod_launch = pod_sub.add_parser("launch", help="start a supervised worker in tmux")
    pod_launch.add_argument("--host", required=True, help="ssh target (user@host)")
    pod_launch.add_argument("--workdir", required=True, help="remote working directory")
    pod_launch.add_argument("--session", required=True, help="tmux session name")
    pod_launch.add_argument(
        "--stagger-vram-mib", type=int, default=6144,
        help="free VRAM required before starting (default: %(default)s)",
    )
    pod_launch.add_argument(
        "--on-checkpoint", default=None, help="hook command run at each retry checkpoint",
    )
    pod_launch.add_argument(
        "--max-retries", type=int, default=2,
        help="worker retries before marking ERROR (default: %(default)s)",
    )
    pod_launch.add_argument(
        "--stall-timeout-sec", type=int, default=1200,
        help="kill worker when no log progress and GPU util < 2%% for this "
             "long; 0 disables (default: %(default)s)",
    )
    pod_launch.add_argument(
        "--max-log-silence-sec", type=int, default=900,
        help="unconditionally abort worker (exit 78, 0 retries) when log stops "
             "growing for this long regardless of GPU/CPU util; 0 disables (default: %(default)s)",
    )
    pod_launch.add_argument(
        "--grace-on-error-sec", type=int, default=0,
        help="on deterministic fast-fail, publish LEASE_GRACE with "
             "grace_until and sleep this long before ERROR "
             "(default: %(default)s)",
    )
    pod_launch.add_argument(
        "--profile", dest="sub_profile", choices=("gpu-foundry", "cpu-bounty"), default=None,
        help="pod profile (default: gpu-foundry)",
    )
    pod_launch.add_argument(
        "worker_cmd", nargs="*", metavar="worker_cmd",
        help="worker command to run on the pod (after --)",
    )
    pod_launch.set_defaults(handler=_run_pod_launch)

    pod_wait = pod_sub.add_parser("wait", help="blocking zero-token status monitor")
    pod_wait.add_argument("--host", required=True, help="ssh target (user@host)")
    pod_wait.add_argument("--workdir", required=True, help="remote working directory")
    pod_wait.add_argument(
        "--max-wait-sec", type=int, default=180,
        help="maximum blocking wait in seconds (default: %(default)s)",
    )
    pod_wait.add_argument(
        "--poll-interval-sec", type=int, default=15,
        help="status poll interval in seconds (default: %(default)s)",
    )
    pod_wait.add_argument(
        "--local-dir", default=None,
        help="sync destination triggered on RETRYING/DONE/ERROR",
    )
    pod_wait.add_argument(
        "--max-idle-gpu-sec", type=int, default=0,
        help="abort with STALLED after GPU idle >= this many seconds with no log growth (0 disables)",
    )
    pod_wait.add_argument(
        "--min-gpu-util", type=int, default=5,
        help="GPU utilization %% at or below which a poll counts as idle (default: %(default)s)",
    )
    pod_wait.add_argument(
        "--session", default=None,
        help="remote tmux session name to kill on idle-stall or --abort-on-timeout",
    )
    pod_wait.add_argument(
        "--stop-sync-daemon", action="store_true",
        help="stop the local pod sync daemon on terminal exit instead of one-shot sync",
    )
    pod_wait.add_argument(
        "--abort-on-timeout", action="store_true",
        help="kill remote session and return 1 on --max-wait-sec instead of exit 124",
    )
    pod_wait.add_argument(
        "--on-finish-cmd", default=None,
        help="local shell command executed on terminal exit (HARNESS_POD_* env vars)",
    )
    pod_wait.add_argument(
        "--profile", dest="sub_profile", choices=("gpu-foundry", "cpu-bounty"), default=None,
        help="pod profile (default: gpu-foundry)",
    )
    pod_wait.set_defaults(handler=_run_pod_wait)

    pod_logs = pod_sub.add_parser("logs", help="inspect or stream live pod logs and GPU status")
    pod_logs.add_argument("--host", required=True, help="ssh target (user@host)")
    pod_logs.add_argument("--workdir", required=True, help="remote working directory")
    pod_logs.add_argument(
        "-n", "--lines", type=int, default=60,
        help="number of recent worker.log lines to show (default: %(default)s)",
    )
    pod_logs.add_argument(
        "-f", "--follow", action="store_true",
        help="follow live worker.log and lm_eval_live.log stream",
    )
    pod_logs.set_defaults(handler=_run_pod_logs)

    herdr_cmd = subparsers.add_parser(
        "herdr", help="report agent progress to a herdr pane")
    herdr_sub = herdr_cmd.add_subparsers(dest="herdr_command", metavar="herdr_command")

    herdr_status = herdr_sub.add_parser(
        "status", help="print herdr environment status as JSON")
    herdr_status.set_defaults(handler=_run_herdr_status)

    herdr_report = herdr_sub.add_parser("report", help="report agent task state to herdr")
    herdr_report.add_argument("--task-id", required=True, help="task identifier")
    herdr_report.add_argument(
        "--state", required=True,
        choices=("working", "blocked", "done", "error", "idle", "clear"),
        help="agent state to report")
    herdr_report.add_argument("--model", default=None, help="model ID token")
    herdr_report.add_argument("--step", type=int, default=None, help="current step number")
    herdr_report.add_argument("--max-steps", type=int, default=None, help="step budget")
    herdr_report.add_argument("--cost", type=float, default=None, help="cost so far in USD")
    herdr_report.add_argument("--budget", type=float, default=None, help="cost budget in USD")
    herdr_report.add_argument("--guard-hits", type=int, default=None, help="guard hit count")
    herdr_report.add_argument("--reason", default=None, help="block reason")
    herdr_report.add_argument("--phase", default=None, help="free-form phase label")
    herdr_report.add_argument(
        "--force-osc", action="store_true", help="emit OSC 7501 even without HERDR_ENV")
    herdr_report.set_defaults(handler=_run_herdr_report)

    herdr_release = herdr_sub.add_parser(
        "release", help="release the herdr pane from this agent")
    herdr_release.add_argument(
        "--force-osc", action="store_true", help="emit OSC 7501 even without HERDR_ENV")
    herdr_release.set_defaults(handler=_run_herdr_release)

    herdr_spawn = herdr_sub.add_parser("spawn", help="spawn a worker pane via herdr")
    herdr_spawn.add_argument("--title", default=None, help="pane title")
    herdr_spawn.add_argument(
        "--direction", choices=("right", "down"), default="right",
        help="split direction (default: %(default)s)")
    herdr_spawn.add_argument("--cwd", default=None, help="working directory for the pane")
    herdr_spawn.add_argument("--focus", action="store_true", help="focus the new pane")
    herdr_spawn.add_argument(
        "command_argv", nargs=argparse.REMAINDER, metavar="-- <cmd...>",
        help="worker command to run in the pane (after --)")
    herdr_spawn.set_defaults(handler=_run_herdr_spawn)

    herdr_dashboard = herdr_sub.add_parser(
        "dashboard-json", help="print Herdr dashboard data as JSON")
    herdr_dashboard.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)",
    )
    herdr_dashboard.add_argument(
        "--run-id", default=None,
        help="run id to select for the trace view (default: newest run)")
    herdr_dashboard.add_argument(
        "--limit", type=int, default=10,
        help="number of recent runs to include (default: %(default)s)")
    herdr_dashboard.add_argument(
        "--days", type=int, default=None,
        help="filter runs to last N days")
    herdr_dashboard.add_argument(
        "--project", type=str, default=None,
        help="filter runs by project")
    herdr_dashboard.set_defaults(handler=_run_herdr_dashboard_json)

    herdr_action = herdr_sub.add_parser(
        "action", help="run dashboard actions (retry, escalate, abort)")
    herdr_action_sub = herdr_action.add_subparsers(
        dest="herdr_action", metavar="action")

    herdr_action_retry = herdr_action_sub.add_parser(
        "retry", help="retry a run")
    herdr_action_retry.add_argument("--run-id", required=True, help="run id")
    herdr_action_retry.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)")
    herdr_action_retry.set_defaults(handler=_run_herdr_action)

    herdr_action_escalate = herdr_action_sub.add_parser(
        "escalate", help="escalate a run with a model override")
    herdr_action_escalate.add_argument("--run-id", required=True, help="run id")
    herdr_action_escalate.add_argument("--model", default=None, help="model ID token")
    herdr_action_escalate.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)")
    herdr_action_escalate.set_defaults(handler=_run_herdr_action)

    herdr_action_abort = herdr_action_sub.add_parser(
        "abort", help="abort a run")
    herdr_action_abort.add_argument("--run-id", required=True, help="run id")
    herdr_action_abort.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)")
    herdr_action_abort.set_defaults(handler=_run_herdr_action)

    herdr_action_revert = herdr_action_sub.add_parser(
        "revert", help="revert a run's file changes")
    herdr_action_revert.add_argument("--run-id", required=True, help="run id")
    herdr_action_revert.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)")
    herdr_action_revert.add_argument("--force", action="store_true")
    herdr_action_revert.set_defaults(handler=_run_herdr_action)

    herdr_action_apply = herdr_action_sub.add_parser(
        "apply-patch", help="apply a run's changes.patch")
    herdr_action_apply.add_argument("--run-id", required=True, help="run id")
    herdr_action_apply.add_argument(
        "--state-dir",
        default=default_state_dir,
        help="state directory containing runs/ (default: %(default)s)")
    herdr_action_apply.add_argument("--force", action="store_true")
    herdr_action_apply.set_defaults(handler=_run_herdr_action)

    herdr_ui = herdr_sub.add_parser("ui", help="open the dashboard pane via herdr-app")
    herdr_ui.add_argument(
        "--direction", choices=("right", "down"), default="right",
        help="split direction (default: %(default)s)")
    herdr_ui.set_defaults(handler=_run_herdr_ui)

    canary = subparsers.add_parser(
        "canary", help="run the local zero-cost OpenCode guard-plugin canary")
    canary.add_argument(
        "--state-dir", default=default_state_dir,
        help="state directory for the canary stamp cache (default: %(default)s)")
    canary.add_argument("--json", action="store_true", help="print raw JSON stamp")
    canary.set_defaults(handler=_run_canary)

    quick_cmd = subparsers.add_parser(
        'quick',
        help='Compile a task spec from flags and run it immediately.',
    )
    quick_cmd.add_argument('-d', '--directory', default=None, help='working directory for the task')
    quick_cmd.add_argument('-f', '--files', nargs='+', required=True, help='files the task may edit')
    quick_cmd.add_argument('-r', '--read-only', nargs='*', default=[], help='read-only context files')
    quick_cmd.add_argument('-t', '--test', nargs='*', default=[], help='test command arguments')
    quick_cmd.add_argument('-p', '--prompt', default=None, help="task prompt ('-' reads stdin)")
    quick_cmd.add_argument('--prompt-file', default=None, help='read the task prompt from a file')
    quick_cmd.add_argument('--id', dest='task_id', default=None, help='explicit task id')
    quick_cmd.add_argument('--model', default=None, help='model override')
    quick_cmd.add_argument('--worktree', action='store_true', help='run in an isolated git worktree')
    quick_cmd.add_argument('--escalate', action='store_true', help='use the escalated teacher model')
    quick_cmd.add_argument('--check', '--dry-run', dest='check', action='store_true', help='print the compiled manifest without running')
    quick_cmd.add_argument('--yes', '-y', action='store_true', help='run non-interactively without confirmation prompts')
    quick_cmd.add_argument('--non-interactive', action='store_true', help='disable interactive TUI output')
    quick_cmd.add_argument('--json', action='store_true', help='emit strict JSON output')
    quick_cmd.add_argument('--state-dir', default=None, help='state directory override')
    quick_cmd.set_defaults(handler=_run_quick)

    resume_cmd = subparsers.add_parser('resume', help='Resume a failed or blocked run.')
    resume_cmd.add_argument('target', nargs='?', default='@last-failed', help='run id or @last-failed/@latest')
    resume_cmd.add_argument('--state-dir', default=None, help='state directory override')
    resume_cmd.add_argument('--escalate', action='store_true', help='resume with the escalated model')
    resume_cmd.add_argument('--model', default=None, help='model override')
    resume_cmd.add_argument('--from', dest='mode_from', choices=('auto', 'checkpoint', 'clean'), default='auto')
    resume_cmd.add_argument('--extra-steps', type=int, default=0)
    resume_cmd.add_argument('--extra-timeout', type=int, default=0)
    resume_cmd.add_argument('--note', default='')
    resume_cmd.add_argument('--force', action='store_true')
    resume_cmd.add_argument('--yes', '-y', action='store_true', help='run non-interactively')
    resume_cmd.add_argument('--non-interactive', action='store_true', help='disable interactive TUI output')
    resume_cmd.add_argument('--json', action='store_true', help='emit strict JSON output')
    resume_cmd.add_argument('--upstream-url', default=None)
    resume_cmd.set_defaults(handler=_run_resume)

    revert_cmd = subparsers.add_parser('revert', help='Revert the file changes a run made.')
    revert_cmd.add_argument('target', nargs='?', default='@latest')
    revert_cmd.add_argument('--state-dir', default=None)
    revert_cmd.add_argument('--force', action='store_true')
    revert_cmd.set_defaults(handler=_run_revert)

    inspect_cmd = subparsers.add_parser('inspect', help='Print a JSON summary of a run.')
    inspect_cmd.add_argument('target', nargs='?', default='@latest')
    inspect_cmd.add_argument('--state-dir', default=None)
    inspect_cmd.set_defaults(handler=_run_inspect)

    reconcile_cmd = subparsers.add_parser('reconcile', help='Reconcile a run from recorded evidence.')
    reconcile_cmd.add_argument('target')
    reconcile_cmd.add_argument('--state-dir', default=None)
    reconcile_cmd.add_argument('--evidence', type=Path, default=None, help='path to a JSON evidence file')
    reconcile_cmd.add_argument('--settle-unexposed', action='store_true')
    reconcile_cmd.add_argument('--verified-by', default=None)
    reconcile_cmd.add_argument('--reason', default=None)
    reconcile_cmd.set_defaults(handler=_run_reconcile)

    diff_cmd = subparsers.add_parser('diff', help='Print (or apply) the changes.patch of a run.')
    diff_cmd.add_argument('target', nargs='?', default='@latest')
    diff_cmd.add_argument('--state-dir', default=None)
    diff_cmd.add_argument('--apply', action='store_true')
    diff_cmd.add_argument('--force', action='store_true')
    diff_cmd.set_defaults(handler=_run_diff)

    doctor_cmd = subparsers.add_parser('doctor', help='Health-check the state directory.')
    doctor_cmd.add_argument('--state-dir', default=default_state_dir)
    doctor_cmd.add_argument('--days', type=int, default=3)
    doctor_cmd.add_argument('--fix-unsettled', action='store_true')
    doctor_cmd.add_argument('--prune-worktrees', action='store_true')
    doctor_cmd.add_argument('--report-html', default=None, help='optional path to write HTML telemetry report')
    doctor_cmd.add_argument('--yes', '-y', action='store_true')
    doctor_cmd.add_argument('--non-interactive', action='store_true')
    doctor_cmd.add_argument('--json', action='store_true')
    doctor_cmd.set_defaults(handler=_run_doctor)

    tui_cmd = subparsers.add_parser(
        'tui',
        help='Interactive TUI cockpit for runs, diffs, escalation, and provider latency.',
    )
    tui_cmd.add_argument('--state-dir', default=default_state_dir)
    tui_cmd.add_argument('--days', type=int, default=3)
    tui_cmd.add_argument('--limit', type=int, default=8)
    tui_cmd.add_argument('--report-html', default=None, help='optional path to write HTML report')
    tui_cmd.add_argument('--yes', '-y', action='store_true')
    tui_cmd.add_argument('--non-interactive', action='store_true')
    tui_cmd.add_argument('--json', action='store_true')
    tui_cmd.set_defaults(handler=_run_tui)

    provenance_cmd = subparsers.add_parser('provenance', help='Show provenance for a run or plan.')
    provenance_cmd.add_argument('target', nargs='?', default='@latest')
    provenance_cmd.add_argument('--plan', dest='plan_id', default=None)
    provenance_cmd.add_argument('--state-dir', default=default_state_dir)
    provenance_cmd.add_argument('--json', action='store_true')
    provenance_cmd.set_defaults(handler=_run_provenance)

    gc_cmd = subparsers.add_parser('gc', help='Garbage-collect stale unheld lockfiles in the state directory.')
    gc_cmd.add_argument('--state-dir', default=default_state_dir)
    gc_cmd.add_argument('--lock-age-hours', type=float, default=6.0, help='Minimum lockfile age in hours (default: 6)')
    gc_cmd.add_argument('--dry-run', action='store_true', help='Report stale locks without deleting')
    gc_cmd.add_argument('--json', action='store_true')
    gc_cmd.set_defaults(handler=_run_gc)

    scout_cmd = subparsers.add_parser(
        'scout',
        help='Read-only multi-turn scout and anti-skimming packet verifier.',
    )
    scout_cmd.add_argument('--repo', default='.')
    scout_cmd.add_argument('--file', action='append', default=[], dest='files')
    scout_cmd.add_argument('--verify-packet', default=None)
    scout_cmd.add_argument('--queries-file', default=None)
    scout_cmd.add_argument('--no-fast-safe', action='store_true')
    scout_cmd.add_argument('--upstream-url', default=None)
    scout_cmd.add_argument('--model', default=None)
    scout_cmd.add_argument('--max-rounds', type=int, default=3)
    scout_cmd.add_argument('--json', action='store_true')
    scout_cmd.set_defaults(handler=_run_scout)

    return parser


def _run_scout(args: argparse.Namespace) -> int:
    try:
        scout = importlib.import_module("harness.scout")
        queries = None
        if getattr(args, "queries_file", None):
            with open(args.queries_file, "r", encoding="utf-8") as handle:
                queries = json.load(handle)
            if isinstance(queries, dict):
                queries = queries.get("queries")
        res = scout.run_scout(
            Path(args.repo),
            list(getattr(args, "files", None) or []),
            verify_packet_path=Path(args.verify_packet) if getattr(args, "verify_packet", None) else None,
            fast_safe=not getattr(args, "no_fast_safe", False),
            queries_json=queries,
            upstream_url=getattr(args, "upstream_url", None),
            model=getattr(args, "model", None),
            max_rounds=getattr(args, "max_rounds", 3),
        )
    except (ValueError, OSError) as exc:
        print(f"scout: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2, sort_keys=True, default=str))
    else:
        print(f"scout: verdict={res.get('verdict', 'UNKNOWN')} passed={res.get('passed', True)} "
              f"cost_usd={res.get('cost_usd', 0.0):.4f}")
        if res.get("missing_files"):
            print("missing_files: " + ", ".join(res["missing_files"]))
        if res.get("tail_quote_errors"):
            print("tail_quote_errors:\n  " + "\n  ".join(res["tail_quote_errors"]))
    return 0 if res.get("passed", True) else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``harness`` CLI; returns a process exit code."""
    from harness.tui import effective_interactive

    effective_argv = sys.argv[1:] if argv is None else list(argv)
    if not effective_argv and effective_interactive():
        effective_argv = ["tui"]
    parser = _build_parser()
    args = parser.parse_args(effective_argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help(sys.stderr)
        return 2
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
