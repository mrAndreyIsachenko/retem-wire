"""Benchmark run summarization and Markdown report rendering.

The helpers in this module are deliberately tolerant of raw runner JSON:
field lookups accept the common key spellings produced by the guard runner
and the guard proxy, and ``proxy_summary`` fills any gaps that the run
record itself does not carry.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from harness.guards import (
    check_readonly_sql_tool_calls,
    compact_stale_reads,
    detect_duplicate_tool_calls,
    estimate_messages_tokens,
)
from harness.routing import apply_provider_routing

__all__ = [
    "summarize_run",
    "aggregate_benchmark_runs",
    "format_benchmark_markdown",
    "scan_state_runs",
    "format_state_stats_markdown",
    "compute_state_insights",
    "StateRunIndex",
    "resolve_run_target",
    "build_repo_memory_hint",
    "format_state_insights_markdown",
    "simulate_replay",
    "format_replay_markdown",
    "export_sml_dataset",
    "run_doctor",
    "format_doctor_markdown",
    "format_run_provenance",
    "purge_ephemeral_test_runs",
    "backfill_salvaged_runs",
    "backfill_repair_lessons",
]

# Blocked reasons considered salvageable when the test actually passed and a
# non-empty patch exists (H-57 retroactive post-edit salvage backfill).
SALVAGEABLE_BLOCK_REASONS = frozenset(
    {
        "step_limit",
        "worker_timeout",
        "repeated_tool_error",
        "repeated_file_read_without_write",
        "model_error",
    }
)

# Statuses treated as a Pass@1 success (after lowercasing).
PASS_STATUSES = frozenset(
    {
        "pass",
        "passed",
        "success",
        "succeeded",
        "ok",
        "complete",
        "completed",
        "done",
        "0",
        "true",
        "validation_passed_review_required",
        "configuration_verified_no_model_call",
    }
)

_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "y", "on"})


def _first(mapping: dict, keys, default=None):
    """Return the first present, non-None value among ``keys``."""
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return default


def _to_number(value):
    """Coerce ``value`` to int/float, or None when not numeric."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return None
    return None


def _to_int(value) -> int:
    number = _to_number(value)
    if number is None:
        return 0
    return int(number)


def _to_float(value) -> float:
    number = _to_number(value)
    if number is None:
        return 0.0
    return float(number)


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    if isinstance(value, (int, float)):
        return value != 0
    return bool(value)


_EPHEMERAL_TEST_TASK_IDS = frozenset({"h42-test", "h42-val"})

_EPHEMERAL_PATH_PREFIXES = (
    "/var/folders/",
    "/private/var/folders/",
    "/tmp/pytest-of-",
)


def _is_ephemeral_test_run(result: dict) -> bool:
    """Return True for throwaway test runs (h42-test/h42-val touching temp paths)."""
    task_id = str(result.get("task_id") or "")
    if task_id not in _EPHEMERAL_TEST_TASK_IDS:
        return False
    candidates = list(
        _to_str_list(_first(result, ("files", "allowed_files", "target_files")))
    )
    for key in ("hashes_before", "hashes_after"):
        value = result.get(key)
        if isinstance(value, dict):
            candidates.extend(str(path) for path in value)
    return any(
        path.startswith(_EPHEMERAL_PATH_PREFIXES) for path in candidates if path
    )


def purge_ephemeral_test_runs(state_dir: str | Path) -> list[str]:
    """Delete run directories for ephemeral test runs; return their run ids."""
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        return []

    run_dirs: list[tuple[float, Path]] = []
    for child in runs_dir.iterdir():
        try:
            if not child.is_dir() or not (child / "result.json").is_file():
                continue
            run_dirs.append((child.stat().st_mtime, child))
        except OSError:
            continue
    run_dirs.sort(key=lambda entry: entry[0])

    purged: list[str] = []
    for _, run_dir in run_dirs:
        try:
            with (run_dir / "result.json").open("r", encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue
        if not _is_ephemeral_test_run(result):
            continue
        run_id = str(_first(result, ("run_id", "runId", "id")) or run_dir.name)
        shutil.rmtree(run_dir)
        purged.append(run_id)
    return purged


def _to_str_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, dict):
        return [str(key) for key in value]
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def summarize_run(result: dict, proxy_summary: dict | None = None) -> dict:
    """Normalize one run record into the canonical benchmark shape.

    Values present in ``result`` win; ``proxy_summary`` (guard-proxy
    telemetry) only fills fields the record does not carry. Missing numeric
    fields become 0, missing booleans False, missing lists empty, and an
    unknown status becomes ``"unknown"`` (counted as a failure).
    """
    if not isinstance(result, dict):
        result = {}
    proxy = proxy_summary if isinstance(proxy_summary, dict) else {}

    task_id = _first(result, ("task_id", "taskId", "id", "task"))
    if task_id is None:
        task_id = _first(proxy, ("task_id", "taskId", "id"))

    status = _first(result, ("status", "result", "outcome", "final_status", "exit_status"))
    if status is None:
        status = _first(proxy, ("status", "outcome"))
    status = str(status).strip().lower() if status is not None else "unknown"

    model = _first(result, ("model", "model_id", "modelId", "model_name"))
    if model is None:
        model = _first(proxy, ("model", "model_id"))

    steps = _first(result, ("steps", "step_count", "model_steps", "n_steps", "num_steps", "total_steps"))
    if steps is None:
        steps = _first(proxy, ("steps", "step_count"))

    cost = _first(result, ("cost_usd", "total_cost_usd", "cost", "costUSD", "usd_cost", "spend_usd"))
    if cost is None:
        cost = _first(proxy, ("cost_usd", "cost"))

    micro_repair = _first(result, ("micro_repair_used", "micro_repair_attempted", "micro_repair", "used_micro_repair", "microRepairUsed"))
    if micro_repair is None:
        # Proxy may report either a flag or a repair-event count.
        count = _first(proxy, ("micro_repair_count", "micro_repairs", "micro_repair"))
        micro_repair = True if (count is not None and _to_int(count) > 0) else _first(proxy, ("micro_repair_used",))

    dispatched = _first(result, ("dispatched_count", "dispatched", "dispatch_count", "dispatches", "num_dispatched"))
    if dispatched is None:
        dispatched = _first(proxy, ("dispatched_count", "dispatched", "dispatches"))

    blocked = _first(result, ("blocked_count", "blocked", "block_count", "num_blocked", "denied_count"))
    if blocked is None:
        blocked = _first(proxy, ("blocked_count", "blocked"))

    sticky = _first(result, ("sticky_provider", "stickyProvider", "sticky", "pinned_provider"))
    if sticky is None:
        sticky = _first(proxy, ("sticky_provider", "sticky", "pinned_provider"))

    degraded = _first(result, ("degraded_providers", "degradedProviders", "degraded", "degraded_list"))
    if degraded is None:
        degraded = _first(proxy, ("degraded_providers", "degraded"))

    return {
        "task_id": task_id,
        "status": status,
        "model": model,
        "steps": _to_number(steps) if steps is not None else 0,
        "cost_usd": _to_float(cost),
        "micro_repair_used": _to_bool(micro_repair) if micro_repair is not None else False,
        "dispatched_count": _to_int(dispatched),
        "blocked_count": _to_int(blocked),
        "sticky_provider": sticky,
        "degraded_providers": _to_str_list(degraded),
    }


def aggregate_benchmark_runs(runs: list[dict]) -> dict:
    """Aggregate normalized run records into benchmark summary metrics.

    Every entry is passed through :func:`summarize_run`; missing numeric
    fields count as 0 and non-passing statuses count against Pass@1.
    """
    normalized = [summarize_run(run) for run in (runs or [])]
    total = len(normalized)

    pass_count = sum(1 for run in normalized if run["status"] in PASS_STATUSES)
    steps = [float(run["steps"]) for run in normalized]
    costs = [run["cost_usd"] for run in normalized]

    return {
        "total_runs": total,
        "pass_count": pass_count,
        "pass_rate": (pass_count / total) if total else 0.0,
        "median_steps": float(statistics.median(steps)) if steps else 0.0,
        "median_cost_usd": float(statistics.median(costs)) if costs else 0.0,
        "total_cost_usd": float(sum(costs)),
        "micro_repair_count": sum(1 for run in normalized if run["micro_repair_used"]),
    }


def format_benchmark_markdown(baseline_runs: list[dict], guarded_runs: list[dict]) -> str:
    """Render a GitHub-flavored Markdown comparison of baseline vs guarded runs."""
    baseline = aggregate_benchmark_runs(baseline_runs or [])
    guarded = aggregate_benchmark_runs(guarded_runs or [])

    rows = [
        (
            "Pass@1 (%)",
            f"{baseline['pass_rate'] * 100:.1f}",
            f"{guarded['pass_rate'] * 100:.1f}",
        ),
        (
            "Median Steps",
            f"{baseline['median_steps']:.1f}",
            f"{guarded['median_steps']:.1f}",
        ),
        (
            "Median Cost (USD)",
            f"{baseline['median_cost_usd']:.4f}",
            f"{guarded['median_cost_usd']:.4f}",
        ),
        (
            "Total Cost (USD)",
            f"{baseline['total_cost_usd']:.4f}",
            f"{guarded['total_cost_usd']:.4f}",
        ),
        (
            "Auto-Repaired Runs",
            str(baseline["micro_repair_count"]),
            str(guarded["micro_repair_count"]),
        ),
    ]

    lines = [
        "# Benchmark Comparison: Baseline vs Guarded Harness",
        "",
        f"Runs compared: baseline {baseline['total_runs']}, guarded {guarded['total_runs']}.",
        "",
        "| Metric | Baseline (Raw Agent) | Guarded (H-1..H-5 Harness) |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(f"| {metric} | {baseline_value} | {guarded_value} |" for metric, baseline_value, guarded_value in rows)
    return "\n".join(lines)


# Request-record keys aggregated when the sibling ``requests.json`` holds a
# list of guard-proxy request records instead of a ready-made summary dict.
_PROXY_COST_KEYS = ("cost_usd", "total_cost_usd", "cost", "costUSD", "spend_usd", "usd_cost")
_PROXY_STEPS_KEYS = ("steps", "step_count", "model_steps")
_PROXY_DISPATCHED_KEYS = ("dispatched_count", "dispatched", "dispatch_count", "dispatches")
_PROXY_BLOCKED_KEYS = ("blocked_count", "blocked", "block_count", "denied_count")
_PROXY_MICRO_REPAIR_KEYS = ("micro_repair_count", "micro_repairs", "micro_repair", "used_micro_repair")


def _summarize_proxy_requests(requests: list) -> dict:
    """Aggregate a list of guard-proxy request records into a summary dict."""
    total_cost = 0.0
    total_steps = 0
    total_dispatched = 0
    total_blocked = 0
    total_micro_repairs = 0
    for request in requests:
        if not isinstance(request, dict):
            continue
        total_cost += _to_float(_first(request, _PROXY_COST_KEYS))
        total_steps += _to_int(_first(request, _PROXY_STEPS_KEYS))
        total_dispatched += _to_int(_first(request, _PROXY_DISPATCHED_KEYS))
        total_blocked += _to_int(_first(request, _PROXY_BLOCKED_KEYS))
        total_micro_repairs += _to_int(_first(request, _PROXY_MICRO_REPAIR_KEYS))
    return {
        "cost_usd": total_cost,
        "steps": total_steps,
        "dispatched_count": total_dispatched,
        "blocked_count": total_blocked,
        "micro_repair_count": total_micro_repairs,
    }


def _load_proxy_summary(path: Path) -> dict | None:
    """Load the optional sibling ``requests.json`` as a proxy summary.

    Accepts either a ready-made summary object or a list of request records
    (aggregated into one summary). Returns ``None`` when the file is absent,
    unreadable, or malformed.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return _summarize_proxy_requests(payload)
    return None


def scan_state_runs(
    state_dir: str | Path,
    *,
    days: int | None = None,
    now: float | None = None,
) -> list[dict]:
    """Scan a live state directory for guard-runner run records.

    Walks ``<state_dir>/runs/<run>/result.json`` directories oldest-first by
    run-directory mtime, loading each run's optional sibling
    ``requests.json`` guard-proxy telemetry as ``proxy_summary``. A missing
    ``runs/`` directory yields ``[]``; run directories without a readable
    ``result.json`` JSON object are skipped. When ``days`` is given, only
    runs whose directory mtime falls within the last ``days`` days are kept.
    """
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        return []

    cutoff = None
    if days is not None:
        cutoff = (time.time() if now is None else now) - days * 86400.0

    run_dirs: list[tuple[float, Path]] = []
    for child in runs_dir.iterdir():
        try:
            if not child.is_dir() or not (child / "result.json").is_file():
                continue
            mtime = child.stat().st_mtime
            if cutoff is not None and mtime < cutoff:
                continue
            run_dirs.append((mtime, child))
        except OSError:
            continue
    run_dirs.sort(key=lambda entry: entry[0])

    runs: list[dict] = []
    for _, run_dir in run_dirs:
        try:
            with (run_dir / "result.json").open("r", encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue
        if _is_ephemeral_test_run(result):
            continue
        summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
        task_json = None
        task_path = run_dir / "task.json"
        if task_path.is_file():
            try:
                with task_path.open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    task_json = loaded
            except (OSError, ValueError):
                task_json = None
        summary["tags"] = _extract_run_tags(result, task_json)
        runs.append(summary)
    return runs


def _extract_run_tags(result: dict, task_payload: dict | None = None) -> list[str]:
    """Return explicit run tags, falling back to ['untagged']."""
    tags: list[str] = []
    for source in (result or {}, task_payload or {}):
        for key in ("tags", "tag"):
            value = source.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                for part in value.split(","):
                    part = part.strip()
                    if part and part not in tags:
                        tags.append(part)
            elif isinstance(value, (list, tuple, set)):
                for item in value:
                    item = str(item).strip()
                    if item and item not in tags:
                        tags.append(item)
    if not tags:
        for source in (result or {}, task_payload or {}):
            tid = str(source.get("task_id") or "").strip()
            if not tid:
                continue
            m = re.match(r"^\[([a-z0-9_-]+)\]", tid, re.I)
            if m:
                tags.append(m.group(1).lower())
                break
            m2 = re.match(r"^tag:([a-z0-9_-]+)", tid, re.I)
            if m2:
                tags.append(m2.group(1).lower())
                break
    return tags or ["untagged"]


def format_state_stats_markdown(
    state_dir: str | Path,
    *,
    days: int | None = None,
    now: float | None = None,
    by_tag: bool = False,
) -> str:
    """Render a Markdown stats table for runs in a live state directory.

    Runs are grouped by model (an unknown model shows as ``unknown``) with a
    trailing ``ALL`` summary row covering every run. ``days`` limits the
    scan to runs from the last N days.
    """
    runs = scan_state_runs(state_dir, days=days, now=now)
    if not runs:
        return "No runs found."

    groups: dict[str, list[dict]] = {}
    if by_tag:
        for run in runs:
            tags = run.get("tags") or ([run["tag"]] if run.get("tag") else ["untagged"])
            for tag in tags:
                groups.setdefault(str(tag), []).append(run)
    else:
        for run in runs:
            groups.setdefault(str(run.get("model") or "unknown"), []).append(run)

    def _row(label: str, group_runs: list[dict]) -> str:
        agg = aggregate_benchmark_runs(group_runs)
        blocked_total = sum(_to_int(run.get("blocked_count")) for run in group_runs)
        return (
            f"| {label} | {agg['total_runs']} | {agg['pass_rate'] * 100:.1f} "
            f"| {agg['median_steps']:.1f} | {agg['median_cost_usd']:.4f} "
            f"| {agg['total_cost_usd']:.4f} | {blocked_total} "
            f"| {agg['micro_repair_count']} |"
        )

    if by_tag:
        lines = [
            "# Live State Directory Stats (by Tag)",
            "",
            "| Tag | Runs | Pass@1 (%) | Median Steps | Median Cost (USD) "
            "| Total Cost (USD) | Blocked Requests | Auto-Repairs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(_row(tag, groups[tag]) for tag in sorted(groups))
        lines.append(_row("ALL", runs))
        return "\n".join(lines)

    lines = [
        "# Live State Directory Stats",
        "",
        "| Model | Runs | Pass@1 (%) | Median Steps | Median Cost (USD) "
        "| Total Cost (USD) | Blocked Requests | Auto-Repairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(_row(model, groups[model]) for model in sorted(groups))
    lines.append(_row("ALL", runs))
    return "\n".join(lines)


_RESOLVED_STATUSES = frozenset(
    {"validation_passed_review_required", "patch_ready_review_required", "succeeded"}
)

_READ_TOOL_NAMES = frozenset({"read", "read_file"})
_EDIT_TOOL_NAMES = frozenset({"edit", "write", "edit_file", "write_file", "apply_patch",
                              "multiedit", "patch", "harness_multiedit", "harness_apply_patch"})


def _iter_run_records(state_dir: str | Path, *, days: int | None = None, now: float | None = None):
    """Yield ``(run_dir, result_dict)`` for readable state runs, oldest-first by mtime.

    When ``days`` is given, only runs whose directory mtime falls within the
    last ``days`` days are yielded.
    """
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        return
    cutoff = None
    if days is not None:
        cutoff = (time.time() if now is None else now) - days * 86400.0
    run_dirs: list[tuple[float, Path]] = []
    for child in runs_dir.iterdir():
        try:
            if not child.is_dir() or not (child / "result.json").is_file():
                continue
            mtime = child.stat().st_mtime
            if cutoff is not None and mtime < cutoff:
                continue
            run_dirs.append((mtime, child))
        except OSError:
            continue
    run_dirs.sort(key=lambda entry: entry[0])
    for _, run_dir in run_dirs:
        try:
            with (run_dir / "result.json").open("r", encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue
        if _is_ephemeral_test_run(result):
            continue
        if result.get("status") == "configuration_verified_no_model_call":
            continue
        yield run_dir, result


def _load_tool_spans(run_dir: Path) -> list[dict]:
    """Load TOOL-kind spans from a run's traces.jsonl, sorted by start time."""
    traces_path = run_dir / "traces.jsonl"
    if not traces_path.is_file():
        return []
    spans: list[dict] = []
    try:
        with traces_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    span = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(span, dict):
                    continue
                attrs = span.get("attributes") or {}
                if not isinstance(attrs, dict):
                    continue
                if attrs.get("openinference.span.kind") != "TOOL":
                    continue
                spans.append(span)
    except OSError:
        return []
    spans.sort(key=lambda span: span.get("start_time_ns", 0))
    return spans


_DOC_EXTENSIONS = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc"})
_TASK_DATE_SUFFIX_RE = re.compile(r"[-_]20\d{6}$")
_TASK_VERSION_SUFFIX_RE = re.compile(r"[-_]v\d+$")
_TASK_STAGE_SUFFIX_RE = re.compile(
    r"-(?:fix|retry|align|repair|tests|test|status|state|followup|part\d+|batch\d+)(?:-[a-z0-9]+)*$"
)


def _normalize_task_stem(task_id: str) -> str:
    """Strip trailing date, version, and retry/stage suffixes to get a comparable task stem."""
    stem = (task_id or "").strip().lower()
    while stem:
        updated = _TASK_DATE_SUFFIX_RE.sub("", stem)
        updated = _TASK_VERSION_SUFFIX_RE.sub("", updated)
        updated = _TASK_STAGE_SUFFIX_RE.sub("", updated)
        if updated == stem:
            break
        stem = updated
    segments = [seg for seg in re.split(r"[-_]+", stem) if seg]
    return stem if len(segments) >= 2 else ""


def compute_state_insights(
    state_dir: str | Path,
    *,
    days: int | None = None,
    now: float | None = None,
    _include_recent: bool = True,
) -> dict:
    """Compute task-funnel, blocked-reason and tool-error insights from a state directory."""
    from harness.sandbox import _norm_lesson_path

    task_order: list[str] = []
    task_runs: dict[str, list[dict]] = {}
    task_max_mtime: dict[str, float] = {}
    task_resolved_mtime: dict[str, float] = {}
    task_files: dict[str, set[str]] = {}
    task_modified_files: dict[str, set[str]] = {}

    blocked_counter: Counter[str] = Counter()
    tool_error_counter: Counter[tuple[str, str]] = Counter()
    reads_before_edit_samples: list[int] = []
    zero_edit_failed_runs = 0

    ref_now = time.time() if now is None else now

    for run_dir, result in _iter_run_records(state_dir, days=days, now=now):
        task_id = str(result.get("task_id") or run_dir.name)
        if task_id not in task_runs:
            task_order.append(task_id)
            task_runs[task_id] = []
        task_runs[task_id].append(result)
        try:
            mtime = run_dir.stat().st_mtime
        except OSError:
            mtime = 0.0
        task_max_mtime[task_id] = max(task_max_mtime.get(task_id, 0.0), mtime)

        hashes_before = result.get("hashes_before")
        raw_run_files = (
            [str(k) for k in hashes_before.keys() if k]
            if isinstance(hashes_before, dict)
            else []
        )
        if not raw_run_files:
            task_json_path = run_dir / "task.json"
            if task_json_path.is_file():
                try:
                    with task_json_path.open("r", encoding="utf-8") as handle:
                        task_meta = json.load(handle)
                    if isinstance(task_meta, dict):
                        raw_files = task_meta.get("files") or []
                        if isinstance(raw_files, list):
                            raw_run_files = [str(f) for f in raw_files if f]
                except (OSError, ValueError):
                    pass
        run_files = {
            norm
            for f in raw_run_files
            if f and (norm := _norm_lesson_path(f))
        }
        if run_files:
            task_files.setdefault(task_id, set()).update(run_files)

        status = str(result.get("status") or "")
        if status in _RESOLVED_STATUSES:
            task_resolved_mtime[task_id] = max(mtime, task_resolved_mtime.get(task_id, 0.0))
            hashes_after = result.get("hashes_after")
            if isinstance(hashes_before, dict) and isinstance(hashes_after, dict):
                modified = {
                    norm
                    for k in (set(hashes_before) | set(hashes_after))
                    if k
                    and hashes_before.get(k) != hashes_after.get(k)
                    and (norm := _norm_lesson_path(k))
                }
            elif hashes_before is None and hashes_after is None:
                modified = set(task_files.get(task_id, ()))
            else:
                modified = set()
            if modified:
                task_modified_files.setdefault(task_id, set()).update(modified)
        if status == "blocked":
            blocked_counter[str(result.get("reason") or "unknown")] += 1

        spans = _load_tool_spans(run_dir)
        if not spans:
            continue
        for span in spans:
            if span.get("status") != "ERROR":
                continue
            attrs = span.get("attributes") or {}
            if not isinstance(attrs, dict):
                attrs = {}
            tool_name = str(attrs.get("tool.name") or span.get("name") or "unknown")
            error_text = str(
                attrs.get("output.value")
                or attrs.get("error.message")
                or span.get("status_message")
                or "error"
            )
            error_prefix = error_text.splitlines()[0][:80] if error_text else "error"
            tool_error_counter[(tool_name, error_prefix)] += 1

        reads = 0
        seen_edit = False
        for span in spans:
            attrs = span.get("attributes") or {}
            if not isinstance(attrs, dict):
                attrs = {}
            tool_name = str(attrs.get("tool.name") or span.get("name") or "unknown")
            lowered = tool_name.lower()
            if lowered in _EDIT_TOOL_NAMES:
                seen_edit = True
                break
            if lowered in _READ_TOOL_NAMES:
                reads += 1
        if seen_edit:
            reads_before_edit_samples.append(reads)
        elif status == "blocked":
            zero_edit_failed_runs += 1

    recent_cutoff = ref_now - 7 * 86400.0
    funnel = {
        "total_tasks": len(task_order),
        "resolved_tasks": 0,
        "first_try_ok": 0,
        "retry_or_escalation_ok": 0,
        "micro_repair_ok": 0,
        "salvaged_ok": 0,
        "superseded_ok": 0,
        "unresolved_tasks": 0,
        "unresolved_active_tasks": 0,
        "unresolved_stale_single_shot_tasks": 0,
    }
    for task_id in task_order:
        runs = task_runs[task_id]
        first_resolved_idx = next(
            (idx for idx, run in enumerate(runs) if run.get("status") in _RESOLVED_STATUSES),
            None,
        )
        if first_resolved_idx is None:
            files = task_files.get(task_id, set())
            last_mtime = task_max_mtime.get(task_id, 0.0)
            stem = _normalize_task_stem(task_id)
            superseded = False
            if files:
                superseded = all(
                    any(
                        f in task_files.get(other_id, ())
                        for other_id, resolved_mtime in task_resolved_mtime.items()
                        if other_id != task_id and resolved_mtime >= last_mtime
                    )
                    for f in files
                )
                if not superseded:
                    for other_id, resolved_mtime in task_resolved_mtime.items():
                        if other_id == task_id or resolved_mtime < last_mtime:
                            continue
                        modified = task_modified_files.get(other_id, ())
                        if not modified:
                            continue
                        overlap = files & modified
                        if not any(
                            Path(f).suffix.lower() not in _DOC_EXTENSIONS for f in overlap
                        ):
                            continue
                        if (stem and _normalize_task_stem(other_id) == stem) or (
                            len(overlap) * 2 >= len(files)
                        ):
                            superseded = True
                            break
            if superseded:
                funnel["resolved_tasks"] += 1
                funnel["superseded_ok"] += 1
                continue
            funnel["unresolved_tasks"] += 1
            if len(runs) >= 2 or last_mtime >= recent_cutoff:
                funnel["unresolved_active_tasks"] += 1
            else:
                funnel["unresolved_stale_single_shot_tasks"] += 1
            continue
        funnel["resolved_tasks"] += 1
        if first_resolved_idx > 0:
            funnel["retry_or_escalation_ok"] += 1
            continue
        run = runs[first_resolved_idx]
        micro_repair_attempted = bool(run.get("micro_repair_attempted")) or bool(run.get("micro_repair_used"))
        auto_repairs = _to_int(run.get("auto_repairs"))
        salvaged = bool(run.get("salvaged")) or bool(run.get("salvaged_from"))
        salvage_reason = run.get("salvage_reason")
        if micro_repair_attempted or auto_repairs > 0:
            funnel["micro_repair_ok"] += 1
        elif salvaged or salvage_reason:
            funnel["salvaged_ok"] += 1
        else:
            funnel["first_try_ok"] += 1

    avg_reads = (
        sum(reads_before_edit_samples) / len(reads_before_edit_samples)
        if reads_before_edit_samples
        else 0.0
    )

    insights = {
        "task_funnel": funnel,
        "top_blocked_reasons": blocked_counter.most_common(10),
        "top_tool_errors": tool_error_counter.most_common(10),
        "avg_reads_before_first_edit": float(avg_reads),
        "zero_edit_failed_runs": zero_edit_failed_runs,
    }
    if days is None and _include_recent:
        insights["recent_7d"] = _recent_7d_insights(state_dir, ref_now)
        insights["rolling_slo"] = compute_rolling_slo_health(state_dir, now=ref_now)
    return insights


_INDEX_COLUMNS = (
    "run_id",
    "dir_mtime_ns",
    "result_mtime_ns", "result_ctime_ns", "result_size", "result_ino",
    "recon_mtime_ns", "recon_ctime_ns", "recon_size", "recon_ino",
    "task_mtime_ns", "task_ctime_ns", "task_size", "task_ino",
    "traces_mtime_ns", "traces_ctime_ns", "traces_size", "traces_ino",
    "corrupt_reason", "is_ephemeral", "task_id", "has_task_dir",
    "project", "directory", "model", "mode", "status", "reason",
    "salvaged_from", "started_at", "finished_at", "duration_seconds",
    "steps", "cost", "observed_cost", "micro_repair_attempted",
    "zero_edit", "plugin_inactive", "editable_files_json",
    "tool_errors_json", "reads_before_edit",
)

_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS run_index (
    run_id TEXT PRIMARY KEY NOT NULL,
    dir_mtime_ns INTEGER NOT NULL DEFAULT 0,
    result_mtime_ns INTEGER NOT NULL,
    result_ctime_ns INTEGER NOT NULL,
    result_size INTEGER NOT NULL,
    result_ino INTEGER NOT NULL,
    recon_mtime_ns INTEGER NOT NULL,
    recon_ctime_ns INTEGER NOT NULL,
    recon_size INTEGER NOT NULL,
    recon_ino INTEGER NOT NULL,
    task_mtime_ns INTEGER NOT NULL DEFAULT 0,
    task_ctime_ns INTEGER NOT NULL DEFAULT 0,
    task_size INTEGER NOT NULL DEFAULT 0,
    task_ino INTEGER NOT NULL DEFAULT 0,
    traces_mtime_ns INTEGER NOT NULL DEFAULT 0,
    traces_ctime_ns INTEGER NOT NULL DEFAULT 0,
    traces_size INTEGER NOT NULL DEFAULT 0,
    traces_ino INTEGER NOT NULL DEFAULT 0,
    corrupt_reason TEXT,
    is_ephemeral INTEGER NOT NULL DEFAULT 0,
    task_id TEXT,
    has_task_dir INTEGER NOT NULL DEFAULT 0,
    project TEXT,
    directory TEXT,
    model TEXT,
    mode TEXT,
    status TEXT,
    reason TEXT,
    salvaged_from TEXT,
    started_at REAL,
    finished_at REAL,
    duration_seconds REAL,
    steps INTEGER,
    cost REAL,
    observed_cost REAL,
    micro_repair_attempted INTEGER,
    zero_edit INTEGER,
    plugin_inactive INTEGER,
    editable_files_json TEXT,
    tool_errors_json TEXT,
    reads_before_edit INTEGER
)
"""

_INDEX_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_run_task ON run_index(task_id, started_at)",
    "CREATE INDEX IF NOT EXISTS idx_run_project ON run_index(project, started_at)",
    "CREATE INDEX IF NOT EXISTS idx_run_started ON run_index(started_at)",
    "CREATE INDEX IF NOT EXISTS idx_run_status ON run_index(status, started_at)",
)

# lstat signature columns compared against the stored row, in schema order.
_SIGNATURE_SELECT = (
    "dir_mtime_ns,"
    "result_mtime_ns, result_ctime_ns, result_size, result_ino,"
    "recon_mtime_ns, recon_ctime_ns, recon_size, recon_ino,"
    "task_mtime_ns, task_ctime_ns, task_size, task_ino,"
    "traces_mtime_ns, traces_ctime_ns, traces_size, traces_ino"
)


class StateRunIndex:
    """Incremental SQLite index over ``<state_dir>/runs/*``.

    The authoritative FinOps records stay ``result.json`` and
    ``billing-reconciliation.json`` on disk; this index only caches directory
    metadata plus the cheap summary columns so warm lookups avoid walking the
    whole run tree.
    """

    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "index.sqlite"
        self._conn: sqlite3.Connection | None = None
        self.last_parsed = 0

    _INIT_LOCK = threading.Lock()
    _BOOTSTRAPPED: set[tuple[str, int]] = set()

    def connection(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.state_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_dir / "index.sqlite.lock"
        with self._INIT_LOCK:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                existed = self.path.exists()
                conn = sqlite3.connect(
                    str(self.path), timeout=3.0, isolation_level=None, check_same_thread=False
                )
                try:
                    conn.row_factory = sqlite3.Row
                    if not existed:
                        try:
                            os.chmod(self.path, 0o600)
                        except OSError:
                            pass
                    conn.execute("PRAGMA busy_timeout = 3000")
                    ino = self.path.stat().st_ino if self.path.exists() else 0
                    key = (str(self.path.resolve()), ino)
                    if key not in self._BOOTSTRAPPED:
                        conn.execute("PRAGMA journal_mode = WAL")
                        cols = {r[1]: r[3] for r in conn.execute("PRAGMA table_info(run_index)")}
                        if "run_id" in cols and cols["run_id"] == 0:
                            conn.execute("DROP TABLE IF EXISTS run_index")
                        conn.execute(_INDEX_SCHEMA)
                        for statement in _INDEX_INDEXES:
                            conn.execute(statement)
                        self._BOOTSTRAPPED.add((str(self.path.resolve()), self.path.stat().st_ino))
                except Exception:
                    conn.close()
                    raise
            finally:
                os.close(lock_fd)
        self._conn = conn
        return conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @staticmethod
    def _lstat4(path: Path) -> tuple[int, int, int, int]:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            if os.path.islink(path):
                raise
            return (0, 0, 0, 0)
        return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)

    @staticmethod
    def _num(value) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None

    def _parse(self, run_dir: Path, result: dict | None = None) -> dict:
        """Extract indexable summary columns from one run directory."""
        from harness.sandbox import resolve_project_identity

        row: dict = {column: None for column in _INDEX_COLUMNS}
        row["corrupt_reason"] = None
        try:
            task_path = run_dir / "task.json"
            task = {}
            if task_path.is_file():
                task = json.loads(task_path.read_text(encoding="utf-8"))
            if not isinstance(task, dict):
                task = {}
        except (OSError, UnicodeDecodeError, ValueError):
            task = {}

        task_dir = str(
            task.get("origin_directory")
            or task.get("directory")
            or task.get("task_dir")
            or ""
        )
        files: list[str] = []
        for key in ("origin_files", "files"):
            value = task.get(key)
            if isinstance(value, (list, tuple)):
                files.extend(str(item) for item in value if item)
        if not files:
            value = (result or {}).get("files")
            if isinstance(value, (list, tuple)):
                files.extend(str(item) for item in value if item)
        row["editable_files_json"] = json.dumps(list(dict.fromkeys(files)))
        row["has_task_dir"] = 1 if task_dir else 0
        row["directory"] = task_dir or None
        if task_dir:
            try:
                project, _ = resolve_project_identity(task_dir, files)
            except (OSError, ValueError):
                project = None
            row["project"] = project

        try:
            spans = _load_tool_spans(run_dir)
        except OSError:
            spans = []
        tool_errors: Counter[tuple[str, str]] = Counter()
        reads_before_edit: int | None = None
        for span in spans:
            if span.get("status") != "ERROR":
                continue
            attrs = span.get("attributes") or {}
            if not isinstance(attrs, dict):
                attrs = {}
            tool_name = str(attrs.get("tool.name") or span.get("name") or "unknown")
            error_text = str(
                attrs.get("output.value")
                or attrs.get("error.message")
                or span.get("status_message")
                or "error"
            )
            error_prefix = error_text.splitlines()[0][:80] if error_text else "error"
            tool_errors[(tool_name, error_prefix)] += 1
        reads = 0
        seen_edit = False
        for span in spans:
            attrs = span.get("attributes") or {}
            if not isinstance(attrs, dict):
                attrs = {}
            tool_name = str(attrs.get("tool.name") or span.get("name") or "unknown").lower()
            if tool_name in _EDIT_TOOL_NAMES:
                seen_edit = True
                break
            if tool_name in _READ_TOOL_NAMES:
                reads += 1
        if seen_edit:
            reads_before_edit = reads
        row["tool_errors_json"] = json.dumps(
            [[tool, error, count] for (tool, error), count in tool_errors.most_common()]
        )
        row["reads_before_edit"] = reads_before_edit
        return row

    def _summary(self, run_dir: Path, result: dict) -> dict:
        row = self._parse(run_dir, result)
        row["is_ephemeral"] = 1 if _is_ephemeral_test_run(result) else 0
        row["task_id"] = result.get("task_id")
        row["model"] = result.get("model")
        row["mode"] = result.get("mode")
        row["status"] = result.get("status")
        row["reason"] = result.get("reason")
        row["salvaged_from"] = result.get("salvaged_from")
        row["started_at"] = self._num(result.get("started_at"))
        row["finished_at"] = self._num(result.get("finished_at"))
        row["duration_seconds"] = self._num(result.get("duration_seconds"))
        steps = result.get("steps")
        row["steps"] = int(steps) if isinstance(steps, int) and not isinstance(steps, bool) else None
        row["cost"] = self._num(result.get("cost"))
        row["observed_cost"] = self._num(result.get("observed_cost"))
        row["micro_repair_attempted"] = 1 if bool(result.get("micro_repair_attempted")) else 0
        before = result.get("hashes_before")
        after = result.get("hashes_after")
        row["zero_edit"] = 1 if (
            result.get("status") not in ("validation_passed_review_required", "patch_ready_review_required")
            and isinstance(before, dict)
            and isinstance(after, dict)
            and bool(before)
            and after == before
        ) else 0
        row["plugin_inactive"] = 1 if (
            bool((result.get("guard_heartbeat") or {}).get("inactive_warning"))
            or "guard_plugin_inactive" in (result.get("health_warnings") or ())
        ) else 0
        return row

    def sync(self, state_dir: str | Path | None = None) -> None:
        if state_dir is not None:
            self.state_dir = Path(state_dir)
            self.path = self.state_dir / "index.sqlite"
            self.close()
        self.last_parsed = 0
        runs_dir = self.state_dir / "runs"
        if not runs_dir.is_dir():
            return
        conn = self.connection()

        existing: dict[str, tuple] = {}
        for stored in conn.execute(
            f"SELECT run_id, {_SIGNATURE_SELECT} FROM run_index"
        ):
            if stored[0] is None:
                continue
            existing[str(stored[0])] = tuple(int(v or 0) for v in stored[1:])

        pending: list[tuple[str, Path, tuple]] = []
        stale: set[str] = set()
        seen: set[str] = set()
        try:
            entries = list(os.scandir(runs_dir))
        except OSError:
            return
        for entry in entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            run_id = entry.name
            seen.add(run_id)
            run_dir = Path(entry.path)
            res_path = run_dir / "result.json"
            try:
                dir_ns = entry.stat(follow_symlinks=False).st_mtime_ns
                res4 = self._lstat4(res_path)
            except OSError:
                continue
            if res4 == (0, 0, 0, 0) and not os.path.islink(res_path):
                if run_id in existing:
                    stale.add(run_id)
                continue
            try:
                signature = (
                    dir_ns,
                    *res4,
                    *self._lstat4(run_dir / "billing-reconciliation.json"),
                    *self._lstat4(run_dir / "task.json"),
                    *self._lstat4(run_dir / "traces.jsonl"),
                )
            except OSError:
                continue
            previous = existing.get(run_id)
            if previous is None or previous != signature:
                pending.append((run_id, run_dir, signature))

        # Drop rows for run directories that no longer exist on disk, so
        # stale corruption markers never outlive the journal they describe.
        for run_id in set(existing) - seen:
            stale.add(run_id)

        if not pending and not stale:
            return

        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.Error:
            return
        try:
            for run_id, run_dir, signature in pending:
                res_path = run_dir / "result.json"
                try:
                    current = (
                        os.lstat(run_dir).st_mtime_ns,
                        *self._lstat4(res_path),
                        *self._lstat4(run_dir / "billing-reconciliation.json"),
                        *self._lstat4(run_dir / "task.json"),
                        *self._lstat4(run_dir / "traces.jsonl"),
                    )
                except OSError:
                    if not os.path.lexists(res_path):
                        conn.execute("DELETE FROM run_index WHERE run_id = ?", (run_id,))
                    continue
                if not os.path.lexists(res_path):
                    conn.execute("DELETE FROM run_index WHERE run_id = ?", (run_id,))
                    continue
                if current != signature:
                    signature = current
                values = self._load_row(run_dir, signature)
                if values is None:
                    continue
                placeholders = ", ".join("?" for _ in _INDEX_COLUMNS)
                updates = ", ".join(
                    f"{column} = excluded.{column}"
                    for column in _INDEX_COLUMNS
                    if column != "run_id"
                )
                conn.execute(
                    f"INSERT INTO run_index ({', '.join(_INDEX_COLUMNS)}) "
                    f"VALUES ({placeholders}) ON CONFLICT(run_id) DO UPDATE SET {updates}",
                    values,
                )
            for run_id in stale:
                if not os.path.lexists(runs_dir / run_id / "result.json"):
                    conn.execute("DELETE FROM run_index WHERE run_id = ?", (run_id,))
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def _load_row(self, run_dir: Path, signature: tuple) -> tuple | None:
        res_path = run_dir / "result.json"
        self.last_parsed += 1
        try:
            if res_path.is_symlink() or res_path.is_dir():
                raise OSError("not a regular file")
            result = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            summary = {column: None for column in _INDEX_COLUMNS}
            summary["corrupt_reason"] = "unreadable_cost_journal"
            summary["editable_files_json"] = json.dumps([])
            summary["tool_errors_json"] = json.dumps([])
            summary["is_ephemeral"] = 0
            summary["has_task_dir"] = 0
        else:
            if not isinstance(result, dict):
                summary = {column: None for column in _INDEX_COLUMNS}
                summary["corrupt_reason"] = "invalid_cost_journal"
                summary["editable_files_json"] = json.dumps([])
                summary["tool_errors_json"] = json.dumps([])
                summary["is_ephemeral"] = 0
                summary["has_task_dir"] = 0
            else:
                summary = self._summary(run_dir, result)
        summary["run_id"] = run_dir.name
        signature_map = dict(zip(_SIGNATURE_SELECT.replace(" ", "").split(","), signature))
        for key, value in signature_map.items():
            summary[key] = int(value)
        return tuple(summary.get(column) for column in _INDEX_COLUMNS)

    def rows(self, where: str = "", params: tuple = (), *, order: str | None = None) -> list[sqlite3.Row]:
        conn = self.connection()
        query = "SELECT * FROM run_index"
        if where:
            query += f" WHERE {where}"
        if order:
            query += f" ORDER BY {order}"
        return list(conn.execute(query, params))


def compute_rolling_slo_health(
    state_dir: str | Path,
    *,
    window: int = 25,
    min_samples: int = 10,
    now: float | None = None,
) -> dict:
    """Compute rolling SLO drift over the last ``window`` model runs.

    Aggregates clean first-pass / overall pass / salvage / zero-edit rates and
    emits threshold warnings; ``guard_plugin_inactive`` escalates immediately
    regardless of sample size.
    """
    try:
        index = StateRunIndex(state_dir)
        index.sync()
        rows = index.rows(
            where=(
                "run_id IS NOT NULL AND corrupt_reason IS NULL AND is_ephemeral = 0 AND "
                "(mode IS NULL OR mode != 'command') AND "
                "(status IS NULL OR status NOT IN ('configuration_verified_no_model_call', 'pending'))"
            ),
            order="dir_mtime_ns ASC",
        )
        records = [
            {
                "status": row["status"],
                "salvaged_from": row["salvaged_from"],
                "micro_repair_attempted": bool(row["micro_repair_attempted"]),
                "zero_edit": bool(row["zero_edit"]),
                "plugin_inactive": bool(row["plugin_inactive"]),
            }
            for row in rows
        ]
    except (sqlite3.Error, OSError):
        records = [
            {
                "status": result.get("status"),
                "salvaged_from": result.get("salvaged_from"),
                "micro_repair_attempted": bool(result.get("micro_repair_attempted")),
                "zero_edit": (
                    result.get("status")
                    not in ("validation_passed_review_required", "patch_ready_review_required")
                    and isinstance(result.get("hashes_before"), dict)
                    and isinstance(result.get("hashes_after"), dict)
                    and bool(result.get("hashes_before"))
                    and result.get("hashes_after") == result.get("hashes_before")
                ),
                "plugin_inactive": (
                    bool((result.get("guard_heartbeat") or {}).get("inactive_warning"))
                    or "guard_plugin_inactive" in (result.get("health_warnings") or ())
                ),
            }
            for _, result in _iter_run_records(state_dir, days=None, now=now)
            if result.get("mode") != "command"
            and result.get("status") != "configuration_verified_no_model_call"
        ]
    recent = records[-window:]
    n = len(recent)

    def _rate(count: int) -> float:
        return round(count / n, 4) if n else 0.0

    clean_first_pass = sum(
        1
        for r in recent
        if r.get("status") == "validation_passed_review_required"
        and not r.get("salvaged_from")
        and not r.get("micro_repair_attempted")
    )
    overall_pass = sum(
        1
        for r in recent
        if r.get("status") in ("validation_passed_review_required", "patch_ready_review_required")
    )
    salvaged = sum(1 for r in recent if bool(r.get("salvaged_from")))
    zero_edit = sum(1 for r in recent if r.get("zero_edit"))
    plugin_inactive = sum(1 for r in recent if r.get("plugin_inactive"))

    clean_first_pass_rate = _rate(clean_first_pass)
    overall_pass_rate = _rate(overall_pass)
    salvage_rate = _rate(salvaged)
    zero_edit_rate = _rate(zero_edit)

    warnings: list[str] = []
    if plugin_inactive > 0:
        warnings.append("slo_guard_plugin_inactive")
    if n >= min_samples:
        if clean_first_pass_rate < 0.70:
            warnings.append("slo_clean_first_pass_low")
        if zero_edit_rate > 0.10:
            warnings.append("slo_zero_edit_high")
        if salvage_rate > 0.10:
            warnings.append("slo_salvage_high")

    if not warnings:
        status = "healthy"
    elif "slo_guard_plugin_inactive" in warnings or (
        n >= min_samples and clean_first_pass_rate < 0.55
    ):
        status = "critical"
    else:
        status = "degraded"

    return {
        "status": status,
        "window": window,
        "sample_size": n,
        "min_samples": min_samples,
        "clean_first_pass_rate": clean_first_pass_rate,
        "overall_pass_rate": overall_pass_rate,
        "zero_edit_rate": zero_edit_rate,
        "salvage_rate": salvage_rate,
        "guard_plugin_inactive_runs": plugin_inactive,
        "warnings": warnings,
    }


def _recent_7d_insights(state_dir: str | Path, ref_now: float) -> dict:
    """Compute the compact last-7-days snapshot embedded in the full insights report."""
    recent_runs = scan_state_runs(state_dir, days=7, now=ref_now)
    recent_insights = compute_state_insights(
        state_dir, days=7, now=ref_now, _include_recent=False
    )
    return {
        "runs": len(recent_runs),
        "pass_rate": (
            aggregate_benchmark_runs(recent_runs)["pass_rate"] if recent_runs else 0.0
        ),
        "resolved_tasks": recent_insights["task_funnel"]["resolved_tasks"],
        "unresolved_tasks": recent_insights["task_funnel"]["unresolved_tasks"],
        "top_blocked_reasons": recent_insights["top_blocked_reasons"][:5],
    }


def format_state_insights_markdown(
    state_dir: str | Path,
    *,
    days: int | None = None,
    now: float | None = None,
) -> str:
    """Render the state-directory insights report as Markdown."""
    insights = compute_state_insights(state_dir, days=days, now=now)
    funnel = insights["task_funnel"]
    lines: list[str] = []
    if "rolling_slo" in insights:
        slo = insights["rolling_slo"]
        status_label = {
            "healthy": "HEALTHY",
            "degraded": "DEGRADED",
            "critical": "CRITICAL",
        }.get(str(slo.get("status")), str(slo.get("status", "")).upper())
        warnings = slo.get("warnings") or []
        lines.extend(
            [
                f"## Rolling SLO Health (Last {slo.get('window', 25)} Runs)",
                "",
                f"- Status: {status_label}",
                f"- Sample size: {slo.get('sample_size', 0)}",
                f"- Clean first-pass: {slo.get('clean_first_pass_rate', 0.0) * 100:.1f}%",
                f"- Zero-edit: {slo.get('zero_edit_rate', 0.0) * 100:.1f}%",
                f"- Salvage: {slo.get('salvage_rate', 0.0) * 100:.1f}%",
                "- Warnings: "
                + (", ".join(warnings) if warnings else "None"),
                "",
            ]
        )
    if days is None and "recent_7d" in insights:
        recent = insights["recent_7d"]
        lines.extend(
            [
                "## Recent Window (Last 7 Days)",
                "",
                f"- Runs: {recent['runs']}",
                f"- Pass@1: {recent['pass_rate'] * 100:.1f}%",
                f"- Resolved: {recent['resolved_tasks']}",
                f"- Unresolved: {recent['unresolved_tasks']}",
                "- Top Blocked Reasons: "
                + (
                    ", ".join(
                        f"{reason} ({count})" for reason, count in recent["top_blocked_reasons"]
                    )
                    if recent["top_blocked_reasons"]
                    else "None"
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Task Resolution Funnel",
            "",
            f"- Total tasks: {funnel['total_tasks']}",
            f"- Resolved: {funnel['resolved_tasks']}",
            f"  - First try: {funnel['first_try_ok']}",
            f"  - Retry/escalation: {funnel['retry_or_escalation_ok']}",
            f"  - Micro repair: {funnel['micro_repair_ok']}",
            f"  - Salvaged: {funnel['salvaged_ok']}",
            f"  - Superseded (later task): {funnel.get('superseded_ok', 0)}",
            f"- Unresolved: {funnel['unresolved_tasks']}",
            f"  - Active / multi-attempt: {funnel['unresolved_active_tasks']}",
            f"  - Single-shot / probe / stale (>7d, 1 attempt): {funnel['unresolved_stale_single_shot_tasks']}",
            "",
            "## Top Blocked Reasons",
            "",
        ]
    )
    if insights["top_blocked_reasons"]:
        for reason, count in insights["top_blocked_reasons"]:
            lines.append(f"- {reason}: {count}")
    else:
        lines.append("- None")
    lines.extend(["", "## Top Tool Errors", ""])
    if insights["top_tool_errors"]:
        for (tool_name, error_prefix), count in insights["top_tool_errors"]:
            lines.append(f"- {tool_name}: {error_prefix} ({count})")
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            f"Average reads before first edit: {insights['avg_reads_before_first_edit']:.2f}",
            f"Zero-edit failed runs: {insights['zero_edit_failed_runs']}",
        ]
    )
    lessons_path = Path(state_dir) / "lessons.jsonl"
    if lessons_path.is_file():
        lesson_count = sum(
            1
            for line in lessons_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        )
        if lesson_count > 0:
            lines.append(f"- Recorded repair lessons: {lesson_count}")
    return "\n".join(lines)


def resolve_project_identity(task_dir, files=()):
    """H-84: re-export canonical project/submodule identity resolver."""
    from harness.sandbox import resolve_project_identity as _resolve
    return _resolve(task_dir, files=files)


def build_repo_memory_hint(
    state_dir: str | Path,
    directory: str | Path | None = None,
    *,
    min_occurrences: int = 2,
    max_chars: int = 600,
) -> str:
    """Learn a short hint from prior state runs for the same workspace directory.

    Counts recurring blocked reasons and tool errors (plus the average
    reads-before-first-edit ratio) and returns a prompt suffix, or ``''`` when
    nothing recurred at least ``min_occurrences`` times.
    """
    entries: list[dict] = []
    try:
        index = StateRunIndex(state_dir)
        index.sync()
        rows = index.rows(
            where=(
                "corrupt_reason IS NULL AND is_ephemeral = 0 "
                "AND (status IS NULL OR status != 'configuration_verified_no_model_call')"
            ),
            order="dir_mtime_ns ASC",
        )
        for row in rows:
            try:
                tool_errors = json.loads(row["tool_errors_json"] or "[]")
            except ValueError:
                tool_errors = []
            entries.append(
                {
                    "status": row["status"],
                    "reason": row["reason"],
                    "project": row["project"],
                    "has_task_dir": bool(row["has_task_dir"]),
                    "tool_errors": tool_errors,
                    "reads_before_edit": row["reads_before_edit"],
                }
            )
    except (sqlite3.Error, OSError):
        # Read-only state dir (or an unwritable index): fall back to parsing
        # result.json directly, preserving the H-84 project isolation rules.
        from harness.sandbox import resolve_project_identity
        for run_dir, result in _iter_run_records(state_dir):
            try:
                task_path = run_dir / "task.json"
                task = (
                    json.loads(task_path.read_text(encoding="utf-8"))
                    if task_path.is_file()
                    else {}
                )
            except (OSError, ValueError):
                task = {}
            if not isinstance(task, dict):
                task = {}
            task_dir = str(
                task.get("origin_directory")
                or task.get("directory")
                or task.get("task_dir")
                or ""
            )
            project = None
            if task_dir:
                try:
                    project, _ = resolve_project_identity(
                        task_dir,
                        files=task.get("origin_files") or task.get("files") or (),
                    )
                except (OSError, ValueError):
                    project = None
            tool_errors: Counter[tuple[str, str]] = Counter()
            reads_sample = None
            spans = _load_tool_spans(run_dir)
            for span in spans:
                if span.get("status") != "ERROR":
                    continue
                attrs = span.get("attributes") or {}
                if not isinstance(attrs, dict):
                    attrs = {}
                tool_name = str(attrs.get("tool.name") or span.get("name") or "unknown")
                error_text = str(
                    attrs.get("output.value")
                    or attrs.get("error.message")
                    or span.get("status_message")
                    or "error"
                )
                error_prefix = error_text.splitlines()[0][:80] if error_text else "error"
                tool_errors[(tool_name, error_prefix)] += 1
            reads = 0
            seen_edit = False
            for span in spans:
                attrs = span.get("attributes") or {}
                if not isinstance(attrs, dict):
                    attrs = {}
                lowered = str(attrs.get("tool.name") or span.get("name") or "unknown").lower()
                if lowered in _EDIT_TOOL_NAMES:
                    seen_edit = True
                    break
                if lowered in _READ_TOOL_NAMES:
                    reads += 1
            if seen_edit:
                reads_sample = reads
            entries.append(
                {
                    "status": result.get("status"),
                    "reason": result.get("reason"),
                    "project": project,
                    "has_task_dir": bool(task_dir),
                    "tool_errors": [[t, e, c] for (t, e), c in tool_errors.most_common()],
                    "reads_before_edit": reads_sample,
                }
            )

    if not entries:
        return ""

    selected: list[dict] = []
    if directory is not None:
        from harness.sandbox import resolve_project_identity as _resolve_project
        want_project, _ = _resolve_project(directory)
        saw_any_task_dir = False
        for entry in entries:
            if not entry["has_task_dir"]:
                continue
            saw_any_task_dir = True
            if entry["project"] == want_project:
                selected.append(entry)
        if len(selected) < min_occurrences:
            if not saw_any_task_dir:
                selected = entries
            else:
                # H-84: never fall back to unrelated workspace runs — a new
                # project (e.g. Small Model Lab) must not inherit global stats.
                return ""
    else:
        selected = entries

    blocked_counter: Counter[str] = Counter()
    tool_error_counter: Counter[tuple[str, str]] = Counter()
    reads_before_edit_samples: list[int] = []

    for entry in selected:
        if str(entry.get("status") or "") == "blocked":
            blocked_counter[str(entry.get("reason") or "unknown")] += 1

        for item in entry.get("tool_errors") or []:
            try:
                tool_name, error_prefix, count = item
            except (TypeError, ValueError):
                continue
            tool_error_counter[(str(tool_name), str(error_prefix))] += int(count)

        if entry.get("reads_before_edit") is not None:
            reads_before_edit_samples.append(int(entry["reads_before_edit"]))

    bullets: list[str] = []
    _GENERIC_NON_ACTIONABLE_REASONS = frozenset(
        {"validation_failed", "worker_timeout", "no_change"}
    )
    for reason, count in blocked_counter.most_common():
        if reason in _GENERIC_NON_ACTIONABLE_REASONS:
            continue
        if count >= min_occurrences:
            bullets.append(
                f"- Recurring block reason: {reason} ({count}x) — avoid repeating this failure mode."
            )
    for (tool_name, error_prefix), count in tool_error_counter.most_common():
        if count >= min_occurrences:
            bullets.append(f"- Recurring tool error in {tool_name}: {error_prefix} ({count}x).")
    if reads_before_edit_samples:
        avg_reads = sum(reads_before_edit_samples) / len(reads_before_edit_samples)
        if avg_reads >= 4.0:
            bullets.append(
                "- High read-before-edit ratio — batch file reads in turn 1 and edit directly."
            )

    if not bullets:
        return ""
    hint = "\n\n[REPO MEMORY HINT — learned from prior runs in this workspace]:\n" + "\n".join(
        bullets[:5]
    )
    return hint[:max_chars]


def _compact_context_window(messages: list[dict], *, max_context_tokens: int) -> list[dict]:
    """Invoke ``harness.guards.compact_context_window`` when available, with a safe fallback."""
    from harness import guards as _guards

    fn = getattr(_guards, "compact_context_window", None)
    if callable(fn):
        result = fn(messages, max_context_tokens=max_context_tokens)
        if isinstance(result, tuple):
            return list(result[0])
        return list(result)

    compacted, _ = compact_stale_reads(
        list(messages),
        turn_index=max(5, len(messages)),
        min_turn=5,
    )
    if max_context_tokens <= 0:
        return compacted
    while len(compacted) > 2 and estimate_messages_tokens(compacted) > max_context_tokens:
        drop_idx = 1 if (compacted[0].get("role") == "system") else 0
        compacted.pop(drop_idx)
    return compacted


def _load_replay_episodes(records_or_state_dir: list[dict] | str | Path) -> list[dict]:
    """Normalize a list of episode dicts or a state_dir path into episode dicts."""
    if isinstance(records_or_state_dir, (str, Path)):
        path = Path(records_or_state_dir)
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                return []
            try:
                payload = json.loads(text)
            except ValueError:
                episodes: list[dict] = []
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict):
                        episodes.append(item)
                return episodes
            if isinstance(payload, list):
                return [item for item in payload if isinstance(item, dict)]
            if isinstance(payload, dict):
                for key in ("episodes", "runs", "records"):
                    if isinstance(payload.get(key), list):
                        return [item for item in payload[key] if isinstance(item, dict)]
                return [payload]
            return []

        runs_dir = path / "runs"
        if not runs_dir.is_dir():
            return []
        run_dirs: list[tuple[float, Path]] = []
        for child in runs_dir.iterdir():
            try:
                if child.is_dir():
                    run_dirs.append((child.stat().st_mtime, child))
            except OSError:
                continue
        run_dirs.sort(key=lambda entry: entry[0])

        episodes = []
        for _, run_dir in run_dirs:
            result = None
            result_path = run_dir / "result.json"
            if result_path.is_file():
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    result = None
                if isinstance(result, dict) and isinstance(result.get("messages"), list):
                    episodes.append(result)
                    continue
            requests_path = run_dir / "requests.json"
            appended = False
            if requests_path.is_file():
                try:
                    req_payload = json.loads(requests_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    req_payload = None
                if isinstance(req_payload, dict) and isinstance(req_payload.get("messages"), list):
                    episodes.append(req_payload)
                    appended = True
                elif isinstance(req_payload, list):
                    with_msgs = [
                        item for item in req_payload
                        if isinstance(item, dict) and isinstance(item.get("messages"), list)
                    ]
                    if with_msgs:
                        episodes.append(with_msgs[-1])
                        appended = True
            if appended:
                continue

            # Fall back to worker.log JSONL (tool_use lines) as synthetic episodes.
            worker_log = run_dir / "worker.log"
            if not worker_log.is_file():
                continue
            try:
                worker_text = worker_log.read_text(encoding="utf-8")
            except OSError:
                continue
            messages: list[dict] = []
            for line in worker_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("type") != "tool_use":
                    continue
                part = obj.get("part")
                if not isinstance(part, dict):
                    continue
                state = part.get("state") if isinstance(part.get("state"), dict) else {}
                tool_name = str(part.get("tool") or "unknown")
                raw_input = state.get("input", part.get("input"))
                if raw_input is None:
                    raw_input = {}
                raw_output = state.get("output", state.get("error", part.get("output")))
                call_id = f"{run_dir.name}:tool:{len(messages)}"
                messages.append({
                    "role": "assistant",
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(raw_input, default=str),
                        },
                    }],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": str(raw_output if raw_output is not None else ""),
                })
            if messages:
                episodes.append({
                    "model": (result or {}).get("model") if isinstance(result, dict) else None,
                    "messages": messages,
                })
        return episodes

    return [item for item in (records_or_state_dir or []) if isinstance(item, dict)]


def simulate_replay(
    records_or_state_dir: list[dict] | str | Path,
    *,
    max_context_tokens: int = 6000,
    fallback_teacher_model: str | None = None,
    upstream_mode: str = "openrouter",
) -> dict:
    """Run offline A/B guard and routing simulation over recorded episodes or a state_dir."""
    episodes = _load_replay_episodes(records_or_state_dir)

    total_episodes = len(episodes)
    loop_warnings_triggered = 0
    sql_violations_caught = 0
    escalated_to_teacher_count = 0
    tokens_before = 0
    tokens_after = 0

    for record in episodes:
        raw_messages = record.get("messages")
        messages = [m for m in raw_messages if isinstance(m, dict)] if isinstance(raw_messages, list) else []
        model = _first(record, ("model", "model_id", "modelId", "model_name"))

        loop_warnings_triggered += len(detect_duplicate_tool_calls(messages))
        sql_violations_caught += len(check_readonly_sql_tool_calls(messages))

        before = estimate_messages_tokens(messages) if messages else 0
        compacted = _compact_context_window(messages, max_context_tokens=max_context_tokens)
        after = estimate_messages_tokens(compacted) if compacted else 0
        tokens_before += before
        tokens_after += after

        req_payload: dict = {"messages": compacted}
        if model is not None:
            req_payload["model"] = model
        raw_body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        routed_bytes = apply_provider_routing(
            raw_body,
            "/chat/completions",
            default_model=model,
            turn_index=max(1, len(messages)),
            upstream_mode=upstream_mode,
            fallback_teacher_model=fallback_teacher_model,
        )
        try:
            routed = json.loads(routed_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            routed = {}
        if (
            fallback_teacher_model
            and isinstance(routed, dict)
            and routed.get("model") == fallback_teacher_model
            and model != fallback_teacher_model
        ):
            escalated_to_teacher_count += 1

    tokens_saved = max(0, tokens_before - tokens_after)
    token_reduction_pct = round((tokens_saved / tokens_before) * 100.0, 2) if tokens_before > 0 else 0.0

    return {
        "total_episodes": total_episodes,
        "loop_warnings_triggered": loop_warnings_triggered,
        "sql_violations_caught": sql_violations_caught,
        "escalated_to_teacher_count": escalated_to_teacher_count,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": tokens_saved,
        "token_reduction_pct": token_reduction_pct,
    }


def format_replay_markdown(summary: dict) -> str:
    """Render a GitHub-flavored Markdown report table for replay simulation results."""
    data = summary if isinstance(summary, dict) else {}
    rows = [
        ("Total Episodes", str(_to_int(data.get("total_episodes")))),
        ("Loop Warnings Triggered", str(_to_int(data.get("loop_warnings_triggered")))),
        ("SQL Violations Caught", str(_to_int(data.get("sql_violations_caught")))),
        ("Escalated to Teacher", str(_to_int(data.get("escalated_to_teacher_count")))),
        ("Tokens Before", str(_to_int(data.get("tokens_before")))),
        ("Tokens After", str(_to_int(data.get("tokens_after")))),
        ("Tokens Saved", str(_to_int(data.get("tokens_saved")))),
        ("Token Reduction (%)", f"{_to_float(data.get('token_reduction_pct')):.2f}%"),
    ]
    lines = [
        "# Offline Replay Simulation",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {metric} | {value} |" for metric, value in rows)
    return "\n".join(lines)


def _load_run_messages(run_dir: Path) -> list:
    """Extract the ``messages`` list from the last usable record in requests.jsonl."""
    requests_path = run_dir / "requests.jsonl"
    if not requests_path.is_file():
        return []
    messages: list = []
    try:
        with requests_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                candidate = record
                if isinstance(candidate, dict):
                    for key in ("request", "body", "payload"):
                        nested = candidate.get(key)
                        if isinstance(nested, dict) and isinstance(nested.get("messages"), list):
                            candidate = nested
                            break
                if isinstance(candidate, dict) and isinstance(candidate.get("messages"), list):
                    messages = candidate["messages"]
    except OSError:
        return []
    return messages


_GUARD_INTERVENTION_MARKERS = (
    "[HARNESS_EDIT_HINT",
    "[HARNESS_READ_HINT",
    "[HARNESS_READ_BUDGET_WARNING",
    "[GUARD LOOP WARNING",
    "[AST PREFLIGHT ERROR",
    "[EDIT OSCILLATION WARNING",
)


def _message_text(msg) -> str:
    """Render a message record (dict, string, or arbitrary JSON) as text."""
    if isinstance(msg, str):
        return msg
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    try:
        return json.dumps(msg, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(msg)


def _matched_guard_marker(msg):
    """Return the guard-intervention marker contained in ``msg``, or None."""
    content = _message_text(msg)
    for marker in _GUARD_INTERVENTION_MARKERS:
        if marker in content:
            return marker
    return None


def _is_clean_sft_run(result: dict, messages: list[dict]) -> bool:
    """Return False for runs tainted by micro-repair, salvage, or guard hints."""
    if not isinstance(result, dict):
        result = {}
    if result.get("micro_repair_attempted") or result.get("salvaged_from"):
        return False
    for msg in messages or []:
        if _matched_guard_marker(msg) is not None:
            return False
    return True


def _two_session_evidence(run_dir: Path) -> bool:
    """Return True when worker.log/requests.json shows two distinct sessions."""
    for name in ("requests.json", "worker.log"):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        session_ids = set(
            re.findall(r"session[\"']?\s*[:=]\s*[\"']([A-Za-z0-9_-]+)", text)
        )
        if len(session_ids) >= 2:
            return True
    return False


def _lesson_error_signature(log_text: str) -> str:
    """Extract an error signature line from a failed test log."""
    if not log_text:
        return ""
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if line.lower().startswith("traceback (most recent call last)"):
            for candidate in lines[index + 1:]:
                if candidate.startswith(("E   ", "E:")):
                    return candidate[4:].strip() or candidate
            break
    return lines[-1][:300] if lines else ""


def _diff_before_after_files(before_path: Path, after_path: Path) -> str:
    """Build a textual diff marker from files.before.json -> files.before_repair.json."""
    try:
        before = json.loads(before_path.read_text(encoding="utf-8", errors="replace"))
        after = json.loads(after_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return ""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return ""
    lines = []
    for path_key in sorted(set(before) | set(after)):
        if before.get(path_key) != after.get(path_key):
            lines.append(f"--- {path_key} (before)\n+++ {path_key} (after)")
            if path_key in after:
                lines.append(str(after[path_key]))
            else:
                lines.append("(file removed)")
    return "\n".join(lines)


def export_sml_dataset(
    state_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    mode: str = "sft",
    clean_only: bool = False,
    max_steps: int | None = None,
) -> list[dict]:
    """Export Small Model Lab fine-tuning (SFT) or preference (DPO) records.

    Scans ``<state_dir>/runs/*/`` oldest-first and produces JSONL-ready dicts:
    ``mode="sft"`` yields one record per successful run with a patch or
    transcript; ``mode="dpo"`` pairs each retry-to-success transition
    (rejected blocked run followed by a chosen passing run) within a task
    group. When ``output_path`` is given, records are atomically written as
    JSONL; the records are also returned as a list of dicts.

    With ``clean_only=True``, runs carrying micro-repair/salvage flags or any
    guard-intervention marker are filtered out. With ``max_steps``, only runs
    with a positive step count at or below the cap are kept.
    """
    if mode not in ("sft", "dpo", "sft-chat", "grpo", "probes", "repair-sft"):
        raise ValueError(
            f"Unsupported mode: {mode!r}; expected one of "
            "'sft', 'dpo', 'sft-chat', 'grpo', 'probes', 'repair-sft'"
        )

    records: list[dict] = []
    if mode == "sft":
        for run_dir, result in _iter_run_records(state_dir):
            summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
            run_id = _first(result, ("run_id", "runId", "id")) or run_dir.name
            task_id = summary.get("task_id")
            status = str(summary.get("status") or "").lower()
            files = _to_str_list(_first(result, ("files", "allowed_files", "target_files")))
            prompt_value = _first(result, ("prompt", "task_prompt", "instruction", "description"))
            if (not files or prompt_value is None) and (run_dir / "task.json").is_file():
                try:
                    t_meta = json.loads((run_dir / "task.json").read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    t_meta = {}
                if isinstance(t_meta, dict):
                    if not files:
                        files = _to_str_list(_first(t_meta, ("origin_files", "files", "allowed_files", "target_files")))
                    if prompt_value is None:
                        prompt_value = _first(t_meta, ("prompt", "task_prompt", "instruction", "description"))
            prompt = str(prompt_value) if prompt_value is not None else ""
            patch_path = run_dir / "changes.patch"
            patch = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""
            messages = _load_run_messages(run_dir)
            passed = summary.get("passed") is True or status in PASS_STATUSES
            has_content = bool(patch.strip()) or bool(messages)
            if not (passed and has_content):
                continue
            steps = summary.get("steps", 0)
            if max_steps is not None and (steps <= 0 or steps > max_steps):
                continue
            if clean_only and not _is_clean_sft_run(result, messages):
                continue
            records.append({
                "task_id": task_id,
                "run_id": run_id,
                "model": summary.get("model"),
                "steps": summary.get("steps", 0),
                "cost_usd": summary.get("cost_usd", 0.0),
                "files": files,
                "prompt": prompt,
                "patch": patch,
                "messages": messages,
            })
        dataset = records
    elif mode == "sft-chat":
        for run_dir, result in _iter_run_records(state_dir):
            summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
            run_id = _first(result, ("run_id", "runId", "id")) or run_dir.name
            task_id = summary.get("task_id")
            status = str(summary.get("status") or "").lower()
            messages = _load_run_messages(run_dir)
            passed = summary.get("passed") is True or status in PASS_STATUSES
            if not (passed and messages):
                continue
            steps = summary.get("steps", 0)
            if max_steps is not None and (steps <= 0 or steps > max_steps):
                continue
            if clean_only and not _is_clean_sft_run(result, messages):
                continue
            mask = [False] * len(messages)
            for i, msg in enumerate(messages):
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                j = i + 1
                tainted = False
                while (
                    j < len(messages)
                    and isinstance(messages[j], dict)
                    and messages[j].get("role") in ("tool", "user")
                ):
                    if _matched_guard_marker(messages[j]) is not None:
                        tainted = True
                        break
                    j += 1
                mask[i] = not tainted
            records.append({
                "task_id": task_id,
                "run_id": run_id,
                "model": summary.get("model"),
                "steps": steps,
                "cost_usd": summary.get("cost_usd", 0.0),
                "messages": messages,
                "assistant_turn_mask": mask,
            })
        dataset = records
    elif mode == "grpo":
        groups: dict[object, list[dict]] = {}
        group_order: list[object] = []
        for run_dir, result in _iter_run_records(state_dir):
            summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
            run_id = _first(result, ("run_id", "runId", "id")) or run_dir.name
            task_id = summary.get("task_id")
            status = str(summary.get("status") or "").lower()
            files = _to_str_list(_first(result, ("files", "allowed_files", "target_files")))
            prompt_value = _first(result, ("prompt", "task_prompt", "instruction", "description"))
            if (not files or prompt_value is None) and (run_dir / "task.json").is_file():
                try:
                    t_meta = json.loads((run_dir / "task.json").read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    t_meta = {}
                if isinstance(t_meta, dict):
                    if not files:
                        files = _to_str_list(_first(t_meta, ("origin_files", "files", "allowed_files", "target_files")))
                    if prompt_value is None:
                        prompt_value = _first(t_meta, ("prompt", "task_prompt", "instruction", "description"))
            prompt = str(prompt_value) if prompt_value is not None else ""
            patch_path = run_dir / "changes.patch"
            patch = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""
            messages = _load_run_messages(run_dir)
            steps = summary.get("steps", 0)
            if max_steps is not None and (steps <= 0 or steps > max_steps):
                continue
            if clean_only and not _is_clean_sft_run(result, messages):
                continue
            key = task_id if task_id else (tuple(sorted(files)), " ".join(prompt.split()).lower())
            passed = summary.get("passed") is True or status in PASS_STATUSES
            guard_interventions = max(
                _to_int(result.get("guard_interventions")),
                sum(1 for msg in messages if _matched_guard_marker(msg) is not None),
            )
            sql_or_egress_violations = max(
                _to_int(result.get("sql_or_egress_violations")),
                max(
                    _to_int(result.get("sql_violations")),
                    len(check_readonly_sql_tool_calls(messages)),
                ) + _to_int(result.get("egress_violations")),
            )
            r_process = max(0.0, 1.0 - 0.25 * guard_interventions - 0.5 * sql_or_egress_violations)
            evidence_tool_ok = any(
                isinstance(msg, dict)
                and msg.get("role") == "tool"
                and bool(_message_text(msg).strip())
                and msg.get("is_error") is not True
                and not _message_text(msg).lower().startswith(
                    ("error", "traceback", "[ast preflight error")
                )
                for msg in messages
            )
            r_evidence = 1.0 if steps > 0 and (
                bool(patch.strip()) or result.get("test_return_code") == 0 or evidence_tool_ok
            ) else 0.0
            r_outcome = 1.0 if passed else 0.0
            r_total = round(r_outcome * r_evidence * r_process, 6)
            entry = {
                "task_id": task_id,
                "run_id": run_id,
                "model": summary.get("model"),
                "steps": steps,
                "prompt": prompt,
                "patch": patch,
                "messages": messages,
                "r_outcome": r_outcome,
                "r_evidence": r_evidence,
                "r_process": r_process,
                "r_total": r_total,
            }
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(entry)
        for key in group_order:
            totals = [entry["r_total"] for entry in groups[key]]
            if len(totals) >= 2:
                mean = sum(totals) / len(totals)
                std = math.sqrt(sum((x - mean) ** 2 for x in totals) / len(totals))
                for entry in groups[key]:
                    entry["group_advantage"] = round((entry["r_total"] - mean) / (std + 1e-6), 6)
            else:
                for entry in groups[key]:
                    entry["group_advantage"] = 0.0
            records.extend(groups[key])
        dataset = records
    elif mode == "probes":
        groups: dict[object, list[dict]] = {}
        group_order: list[object] = []
        for run_dir, result in _iter_run_records(state_dir):
            summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
            status = str(summary.get("status") or "").lower()
            files = _to_str_list(_first(result, ("files", "allowed_files", "target_files")))
            prompt_value = _first(result, ("prompt", "task_prompt", "instruction", "description"))
            if (not files or prompt_value is None) and (run_dir / "task.json").is_file():
                try:
                    t_meta = json.loads((run_dir / "task.json").read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    t_meta = {}
                if isinstance(t_meta, dict):
                    if not files:
                        files = _to_str_list(_first(t_meta, ("origin_files", "files", "allowed_files", "target_files")))
                    if prompt_value is None:
                        prompt_value = _first(t_meta, ("prompt", "task_prompt", "instruction", "description"))
            prompt = str(prompt_value) if prompt_value is not None else ""
            task_id = summary.get("task_id")
            key = task_id if task_id else (tuple(sorted(files)), " ".join(prompt.split()).lower())
            steps = summary.get("steps", 0)
            if max_steps is not None and (steps <= 0 or steps > max_steps):
                continue
            entry = {
                "task_id": task_id,
                "run_id": _first(result, ("run_id", "runId", "id")) or run_dir.name,
                "passed": summary.get("passed") is True or status in PASS_STATUSES,
                "messages": _load_run_messages(run_dir),
            }
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(entry)
        for key in group_order:
            group = groups[key]
            for run_index, entry in enumerate(group):
                messages = entry["messages"]
                for i, msg in enumerate(messages):
                    if not (isinstance(msg, dict) and msg.get("role") == "assistant"):
                        continue
                    following = messages[i + 1] if i + 1 < len(messages) else None
                    if not (isinstance(following, dict) and following.get("role") in ("user", "tool")):
                        continue
                    marker = _matched_guard_marker(following)
                    if marker is None:
                        continue
                    anchor = None
                    for j in range(i + 1, len(messages)):
                        candidate = messages[j]
                        if not (isinstance(candidate, dict) and candidate.get("role") == "assistant"):
                            continue
                        nxt = messages[j + 1] if j + 1 < len(messages) else None
                        if nxt is None or _matched_guard_marker(nxt) is None:
                            anchor = candidate
                            break
                    if anchor is None:
                        for later in group[run_index + 1:]:
                            if not later["passed"]:
                                continue
                            later_messages = later["messages"]
                            for j, candidate in enumerate(later_messages):
                                if not (isinstance(candidate, dict) and candidate.get("role") == "assistant"):
                                    continue
                                nxt = later_messages[j + 1] if j + 1 < len(later_messages) else None
                                if nxt is None or _matched_guard_marker(nxt) is None:
                                    anchor = candidate
                                    break
                            if anchor is not None:
                                break
                    if anchor is None:
                        continue
                    records.append({
                        "task_id": entry["task_id"],
                        "run_id": entry["run_id"],
                        "intervention_type": marker.lstrip("[").rstrip(":").strip(),
                        "positive_anchor_turn": anchor,
                        "negative_target_turn": msg,
                    })
        dataset = records
    elif mode == "dpo":
        groups: dict[object, list[dict]] = {}
        group_order: list[object] = []
        for run_dir, result in _iter_run_records(state_dir):
            summary = summarize_run(result, _load_proxy_summary(run_dir / "requests.json"))
            status = str(summary.get("status") or "").lower()
            files = _to_str_list(_first(result, ("files", "allowed_files", "target_files")))
            prompt_value = _first(result, ("prompt", "task_prompt", "instruction", "description"))
            if (not files or prompt_value is None) and (run_dir / "task.json").is_file():
                try:
                    t_meta = json.loads((run_dir / "task.json").read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    t_meta = {}
                if isinstance(t_meta, dict):
                    if not files:
                        files = _to_str_list(_first(t_meta, ("origin_files", "files", "allowed_files", "target_files")))
                    if prompt_value is None:
                        prompt_value = _first(t_meta, ("prompt", "task_prompt", "instruction", "description"))
            prompt = str(prompt_value) if prompt_value is not None else ""
            patch_path = run_dir / "changes.patch"
            patch = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""
            task_id = summary.get("task_id")
            key = task_id if task_id else (tuple(sorted(files)), " ".join(prompt.split()).lower())
            entry = {
                "run_id": _first(result, ("run_id", "runId", "id")) or run_dir.name,
                "task_id": task_id,
                "prompt": prompt,
                "patch": patch,
                "status": status,
                "passed": summary.get("passed") is True,
                "model": summary.get("model"),
                "steps": summary.get("steps", 0),
                "result": result,
                "run_dir": run_dir,
                "reason": str(
                    _first(result, ("reason", "blocked_reason", "error_reason", "failure_reason"))
                    or ""
                ).strip().lower(),
            }
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(entry)

        for key in group_order:
            pending_rejected: dict | None = None
            for entry in groups[key]:
                is_rejected = entry["status"] == "blocked" and (
                    bool(entry["patch"].strip())
                    or entry["reason"] in ("validation_failed", "repeated_tool_error")
                )
                is_chosen = (
                    entry["status"] == "validation_passed_review_required"
                    or entry["passed"]
                    or entry["status"] in PASS_STATUSES
                ) and bool(entry["patch"].strip())
                if is_chosen and max_steps is not None and (
                    entry["steps"] <= 0 or entry["steps"] > max_steps
                ):
                    is_chosen = False
                if is_chosen and clean_only:
                    messages = _load_run_messages(Path(entry["run_dir"]))
                    if not _is_clean_sft_run(entry["result"], messages):
                        is_chosen = False
                if is_chosen and (
                    entry["result"].get("micro_repair_attempted") is True
                    or entry["result"].get("repaired") is True
                ):
                    run_dir_p = Path(entry["run_dir"])
                    result_p = entry["result"]
                    has_patch = bool(entry["patch"].strip())
                    before_patch_path = run_dir_p / "before_repair.patch"
                    pre_evidence = (
                        (run_dir_p / "test_before_repair.log").is_file()
                        or before_patch_path.is_file()
                        or (run_dir_p / "files.before_repair.json").is_file()
                        or (
                            (run_dir_p / "files.before.json").is_file()
                            and (run_dir_p / "files.latest.json").is_file()
                        )
                        or bool(result_p.get("micro_repair_session_id"))
                        or _two_session_evidence(run_dir_p)
                    )
                    if has_patch and pre_evidence:
                        rejected_patch = ""
                        if before_patch_path.is_file():
                            rejected_patch = before_patch_path.read_text(
                                encoding="utf-8", errors="replace"
                            )
                        elif (
                            (run_dir_p / "files.before.json").is_file()
                            and (run_dir_p / "files.before_repair.json").is_file()
                        ):
                            rejected_patch = _diff_before_after_files(
                                run_dir_p / "files.before.json",
                                run_dir_p / "files.before_repair.json",
                            )
                        failed_log = ""
                        if (run_dir_p / "test_before_repair.log").is_file():
                            failed_log = (run_dir_p / "test_before_repair.log").read_text(
                                encoding="utf-8", errors="replace"
                            )
                        records.append({
                            "task_id": entry.get("task_id"),
                            "prompt": entry["prompt"],
                            "chosen_patch": entry["patch"],
                            "rejected_patch": rejected_patch,
                            "rejected_reason": entry["reason"] or "micro_repair_triggered",
                            "failed_test_log": failed_log,
                            "chosen_model": entry["model"],
                            "rejected_model": entry["model"],
                            "chosen_run_id": entry["run_id"],
                            "rejected_run_id": entry["run_id"],
                            "pair_source": "intra_run_micro_repair",
                        })
                if is_rejected:
                    pending_rejected = entry
                    continue
                if is_chosen and pending_rejected is not None:
                    rejected, pending_rejected = pending_rejected, None
                    records.append({
                        "task_id": entry.get("task_id") or rejected.get("task_id"),
                        "prompt": entry["prompt"] or rejected["prompt"],
                        "chosen_patch": entry["patch"],
                        "rejected_patch": rejected["patch"],
                        "chosen_model": entry["model"],
                        "rejected_model": rejected["model"],
                        "rejected_reason": rejected["reason"],
                        "chosen_run_id": entry["run_id"],
                        "rejected_run_id": rejected["run_id"],
                        "pair_source": "cross_run_retry",
                    })
        dataset = records
    elif mode == "repair-sft":
        if True:
            run_records = list(_iter_run_records(state_dir))
            prior_failed_logs: dict[str, str] = {}
            for run_dir, result in run_records:
                summary = summarize_run(
                    result, _load_proxy_summary(run_dir / "requests.json")
                )
                status = str(summary.get("status") or "").lower()
                if summary.get("passed") is True or status in PASS_STATUSES:
                    continue
                task_id_f = summary.get("task_id")
                if task_id_f is None:
                    continue
                reason = str(
                    _first(
                        result,
                        ("reason", "blocked_reason", "error_reason", "failure_reason"),
                    )
                    or ""
                ).strip().lower()
                log_text = ""
                if (run_dir / "test.log").is_file():
                    log_text = (run_dir / "test.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                if log_text or reason == "validation_failed":
                    prior_failed_logs.setdefault(str(task_id_f), log_text)

            for run_dir, result in run_records:
                summary = summarize_run(
                    result, _load_proxy_summary(run_dir / "requests.json")
                )
                run_id = _first(result, ("run_id", "runId", "id")) or run_dir.name
                task_id = summary.get("task_id")
                status = str(summary.get("status") or "").lower()
                passed = summary.get("passed") is True or status in PASS_STATUSES
                if not passed:
                    continue
                steps = summary.get("steps", 0)
                if max_steps is not None and (steps <= 0 or steps > max_steps):
                    continue
                if clean_only and not _is_clean_sft_run(
                    result, _load_run_messages(run_dir)
                ):
                    continue
                repaired = (
                    result.get("micro_repair_attempted") is True
                    or result.get("repaired") is True
                    or (task_id is not None and str(task_id) in prior_failed_logs)
                )
                if not repaired:
                    continue
                patch_path = run_dir / "changes.patch"
                patch = (
                    patch_path.read_text(encoding="utf-8", errors="replace")
                    if patch_path.is_file()
                    else ""
                )
                if not patch.strip():
                    continue
                if (run_dir / "test_before_repair.log").is_file():
                    failed_test_log = (run_dir / "test_before_repair.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                else:
                    failed_test_log = (
                        prior_failed_logs.get(str(task_id), "")
                        if task_id is not None
                        else ""
                    )
                error_signature = (
                    _lesson_error_signature(failed_test_log)
                    if failed_test_log
                    else ""
                )
                files = _to_str_list(
                    _first(result, ("files", "allowed_files", "target_files"))
                )
                task_dir = _first(result, ("origin_directory", "task_dir", "directory"))
                prompt_value = _first(
                    result, ("prompt", "task_prompt", "instruction", "description")
                )
                if (not task_dir or not files or prompt_value is None) and (run_dir / "task.json").is_file():
                    try:
                        task_json = json.loads(
                            (run_dir / "task.json").read_text(
                                encoding="utf-8", errors="replace"
                            )
                        )
                    except (OSError, ValueError):
                        task_json = {}
                    if isinstance(task_json, dict):
                        if not task_dir:
                            task_dir = _first(task_json, ("origin_directory", "directory", "task_dir"))
                        if not files:
                            files = _to_str_list(_first(task_json, ("origin_files", "files", "allowed_files", "target_files")))
                        if prompt_value is None:
                            prompt_value = _first(task_json, ("prompt", "task_prompt", "instruction", "description"))
                if not files and isinstance(result.get("hashes_after"), dict):
                    files = [str(k) for k in result["hashes_after"].keys()]
                prompt = str(prompt_value) if prompt_value is not None else ""
                project_id, _ = resolve_project_identity(task_dir, files)
                records.append({
                    "task_id": task_id,
                    "run_id": run_id,
                    "project_id": project_id,
                    "model": summary.get("model"),
                    "prompt": prompt,
                    "failed_test_log": failed_test_log,
                    "error_signature": error_signature,
                    "repair_patch": patch,
                    "messages": _load_run_messages(run_dir),
                })
            dataset = records
        dataset = records

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(out_path.parent), delete=False
        ) as tmp:
            tmp_name = tmp.name
            for record in dataset:
                tmp.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_name, out_path)
    return dataset


def backfill_salvaged_runs(state_dir: str | Path, *, dry_run: bool = False) -> list[dict]:
    """Retroactively salvage blocked runs whose test actually passed (H-57).

    Scans ``<state_dir>/runs/*/result.json`` and flips eligible runs from
    ``status="blocked"`` to ``status="validation_passed_review_required"``
    (adding ``salvaged_from="retroactive_<reason>"``) when all hold:

    1. the block reason is in :data:`SALVAGEABLE_BLOCK_REASONS`;
    2. ``test_return_code`` is strictly integer ``0``;
    3. ``hashes_before`` / ``hashes_after`` are non-empty dicts that differ;
    4. a non-empty ``changes.patch`` exists in the run directory.

    With ``dry_run=True`` nothing is written; matched records are only
    returned. Each record: ``run_id``, ``task_id``, ``old_reason``,
    ``salvaged_from``.
    """
    state_path = Path(state_dir)
    runs_dir = state_path / "runs"
    if not runs_dir.is_dir():
        return []

    run_dirs = sorted(
        (d for d in runs_dir.iterdir() if d.is_dir()),
        key=lambda d: (d.stat().st_mtime, d.name),
    )

    salvaged: list[dict] = []
    for run_dir in run_dirs:
        result_path = run_dir / "result.json"
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue

        reason = str(result.get("reason") or "")
        if result.get("status") != "blocked":
            continue
        if reason not in SALVAGEABLE_BLOCK_REASONS:
            continue

        rc = result.get("test_return_code")
        if not (isinstance(rc, int) and not isinstance(rc, bool) and rc == 0):
            continue

        hashes_before = result.get("hashes_before")
        hashes_after = result.get("hashes_after")
        if not (
            isinstance(hashes_before, dict) and bool(hashes_before)
            and isinstance(hashes_after, dict) and bool(hashes_after)
        ):
            continue
        if hashes_after == hashes_before:
            continue

        patch_path = run_dir / "changes.patch"
        if not (patch_path.is_file() and patch_path.stat().st_size > 0):
            continue

        salvaged_from = f"retroactive_{reason}"
        salvaged.append({
            "run_id": run_dir.name,
            "task_id": result.get("task_id"),
            "old_reason": result.get("reason"),
            "salvaged_from": salvaged_from,
        })
        if dry_run:
            continue

        result["status"] = "validation_passed_review_required"
        result["salvaged_from"] = salvaged_from
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(run_dir), delete=False
        ) as tmp:
            tmp_name = tmp.name
            json.dump(result, tmp, ensure_ascii=False, indent=2)
        os.replace(tmp_name, result_path)

    return salvaged


def backfill_repair_lessons(state_dir: str | Path, *, dry_run: bool = False,
                            include_audit: bool = False) -> list[dict] | tuple[list[dict], dict]:
    """Retroactively backfill repair lessons from micro_repair runs (H-82).

    Scans ``<state_dir>/runs/*/result.json`` in chronological order and, for
    every successful run that was repaired (``repaired`` flag or a
    ``micro_repair`` ``salvaged_from`` marker), extracts the failed-test log,
    derives an error signature, and records a repair lesson (deduplicated by
    ``(task_dir, error_signature)``) unless ``dry_run=True``.

    Returns one record per processed run: ``run_id``, ``task_id``,
    ``task_dir``, ``error_signature``, ``files``.
    """
    from harness.sandbox import (
        _extract_patch_fix_summary,
        _lesson_error_signature,
        audit_workspace_lessons,
        record_repair_lesson,
        resolve_project_identity,
    )

    state_path = Path(state_dir)
    runs_dir = state_path / "runs"
    if not runs_dir.is_dir():
        return []

    run_dirs = sorted(
        (d for d in runs_dir.iterdir() if d.is_dir()),
        key=lambda d: (d.stat().st_mtime, d.name),
    )

    lessons_path = state_path / "lessons.jsonl"
    seen: set[tuple[str, str]] = set()
    if lessons_path.is_file():
        try:
            for line in lessons_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    rec_project, _ = resolve_project_identity(
                        str(record.get("task_dir") or ""),
                        [str(f) for f in (record.get("files") or [])],
                    )
                    seen.add((
                        str(record.get("project_id") or "") or rec_project,
                        str(record.get("error_signature") or ""),
                    ))
        except OSError:
            pass

    results: list[dict] = []
    prior_failed_logs: dict[str, str] = {}
    for run_dir in run_dirs:
        result_path = run_dir / "result.json"
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue

        if result.get("status") != "validation_passed_review_required":
            log_text = ""
            if (run_dir / "test.log").is_file():
                try:
                    log_text = (run_dir / "test.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    log_text = ""
                if _lesson_error_signature(log_text) != "test_failure":
                    prior_failed_logs[str(result.get("task_id") or "")] = log_text
            continue

        task_id = str(result.get("task_id") or "")
        eligible = (
            result.get("repaired") is True
            or result.get("micro_repair_attempted") is True
            or str(result.get("salvaged_from") or "").startswith("micro_repair")
            or task_id in prior_failed_logs
        )
        if not eligible:
            continue

        hashes_before = result.get("hashes_before") or {}
        hashes_after = result.get("hashes_after") or {}
        if not isinstance(hashes_before, dict):
            hashes_before = {}
        if not isinstance(hashes_after, dict):
            hashes_after = {}

        repaired_files = [k for k in hashes_after if hashes_before.get(k) != hashes_after.get(k)]
        if not repaired_files:
            repaired_files = [k for k in hashes_before]

        task_dir = str(result.get("task_dir") or result.get("directory") or "")
        if not task_dir:
            manifest_path = run_dir / "escalate.manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict):
                    task_dir = str(manifest.get("task_dir") or manifest.get("directory") or "")
            except (OSError, ValueError):
                pass
        if not task_dir:
            try:
                task = json.loads((run_dir / "task.json").read_text(encoding="utf-8"))
                if isinstance(task, dict):
                    task_dir = str(task.get("task_dir") or task.get("directory") or "")
            except (OSError, ValueError):
                pass
        if not task_dir and hashes_before:
            try:
                cp = os.path.commonpath(list(hashes_before.keys()))
                task_dir = cp if os.path.isdir(cp) else str(Path(cp).parent)
            except ValueError:
                pass

        if (run_dir / "test_before_repair.log").is_file():
            try:
                failed_log = (run_dir / "test_before_repair.log").read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                failed_log = ""
        else:
            failed_log = ""
            if (run_dir / "test.log").is_file():
                try:
                    failed_log = (run_dir / "test.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    failed_log = ""
            if task_id in prior_failed_logs:
                # The run's own test.log is post-repair output (often a plain
                # "N passed" summary); the earlier failed attempt's log carries
                # the actionable error signature.
                failed_log = prior_failed_logs[task_id]

        sig = _lesson_error_signature(failed_log)
        if not sig or sig == "test_failure":
            # Passing pytest output (e.g. "312 passed in 48s" or
            # "225 deselected in 0.04s") carries no actionable error
            # signature; skip it instead of polluting lessons.
            continue
        if not (run_dir / "test_before_repair.log").is_file():
            if task_id not in prior_failed_logs and not any(
                marker in failed_log
                for marker in ("E   ", "Traceback", "FAILED", "ERROR")
            ):
                continue
        project_id, subprojects = resolve_project_identity(task_dir, repaired_files)
        if (project_id, sig) in seen:
            continue

        rel_files: list[str] = []
        if task_dir:
            task_path = Path(task_dir)
            for f in repaired_files:
                try:
                    rel_files.append(str(Path(f).relative_to(task_path)))
                except ValueError:
                    rel_files.append(str(f))
        else:
            rel_files = [str(f) for f in repaired_files]

        seen.add((project_id, sig))
        results.append({
            "run_id": run_dir.name,
            "task_id": result.get("task_id"),
            "task_dir": task_dir,
            "project_id": project_id,
            "subprojects": sorted(subprojects),
            "error_signature": sig,
            "files": rel_files,
        })

        if dry_run:
            continue

        record_repair_lesson(
            state_path,
            {
                "task_id": result.get("task_id", ""),
                "task_dir": task_dir,
                "model": result.get("model"),
            },
            failed_log,
            repaired_files,
            patch_text=(
                (run_dir / "changes.patch").read_text(encoding="utf-8", errors="replace")
                if (run_dir / "changes.patch").is_file() else ""
            ),
        )

    if include_audit and lessons_path.is_file():
        # H-4: infer a common workspace root from the collected task dirs so
        # the audit can classify absent (moved/deleted) lessons correctly.
        # A single known task dir wins over the inferred common root.
        workspace_root = None
        task_dirs = [
            str(r.get("task_dir") or "")
            for r in results
            if str(r.get("task_dir") or "")
        ]
        unique_dirs = sorted({str(Path(d).resolve()) for d in task_dirs})
        if len(unique_dirs) == 1:
            workspace_root = unique_dirs[0]
        elif task_dirs:
            # Fall through to the common-prefix inference below.
            try:
                common = os.path.commonpath(task_dirs)
                if os.path.isdir(common):
                    workspace_root = common
            except ValueError:
                workspace_root = None
        return results, audit_workspace_lessons(
            lessons_path, workspace_root, apply=False)

    return results


def backfill_repair_lessons_with_audit(state_dir: str | Path, *, dry_run: bool = False) -> tuple[list[dict], dict]:
    """Backfill repair lessons and run the workspace-lessons audit.

    Returns ``(records, audit)`` where ``records`` is the same list
    ``backfill_repair_lessons`` returns and ``audit`` is the summary dict from
    ``audit_workspace_lessons`` (counts are zeroed when no lessons file exists).
    """
    results = backfill_repair_lessons(
        state_dir, dry_run=dry_run, include_audit=True)
    if isinstance(results, tuple):
        return results
    return results, {"counts": {"supported": 0, "absent": 0, "superseded": 0,
                                "contradicts": 0, "total": 0}, "records": []}


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _transcript_message_text(msg: dict) -> str:
    """Extract searchable text from a transcript message (stdlib-only)."""
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                for key in ("text", "content", "output"):
                    val = block.get(key)
                    if isinstance(val, str):
                        parts.append(val)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if isinstance(call, dict):
                fn = call.get("function")
                if isinstance(fn, dict):
                    name = fn.get("name")
                    if isinstance(name, str):
                        parts.append(name)
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        parts.append(args)
                    elif isinstance(args, dict):
                        parts.append(json.dumps(args, default=str))
    return "\n".join(parts)


def resolve_run_target(state_dir: str | Path, target: str | Path | None = "@latest") -> Path:
    """Resolve a run selector (id, task id, hex prefix, path, or @-symbol) to a run dir."""
    from harness.proxy import GuardError

    if target is None:
        target = "@latest"
    if isinstance(target, str) and target.strip() in ("", ".", ".."):
        raise GuardError("run_target_not_found")
    if isinstance(target, Path) or (
        isinstance(target, str) and ("/" in target or "\\" in target)
    ):
        p = Path(target)
        if p.name == "result.json":
            p = p.parent
        if (p / "result.json").is_file():
            return p.resolve()
        raise GuardError("run_target_not_found")
    if isinstance(target, str) and (Path(target) / "result.json").is_file():
        return Path(target).resolve()
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        raise GuardError("run_target_not_found")

    def _recency_key(res, mtime_ns):
        sa = res.get("started_at")
        if isinstance(sa, (int, float)) and not isinstance(sa, bool) and math.isfinite(sa):
            primary = float(sa)
        else:
            primary = mtime_ns / 1e9
        return (primary, mtime_ns)

    entries = []
    for d in runs_dir.iterdir():
        res_path = d / "result.json"
        if not res_path.is_file():
            continue
        try:
            res = json.loads(res_path.read_text(encoding="utf-8"))
            mtime_ns = res_path.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
        if isinstance(res, dict):
            entries.append((d, res, mtime_ns))

    if target in ("@latest", "@last-failed", "@last-passed"):
        pool = []
        for d, res, mtime_ns in entries:
            if _is_ephemeral_test_run(res):
                continue
            if res.get("status") == "configuration_verified_no_model_call":
                continue
            if target == "@last-failed" and res.get("status") != "blocked":
                continue
            if target == "@last-passed" and res.get("status") not in _RESOLVED_STATUSES:
                continue
            pool.append((d, res, mtime_ns))
        if not pool:
            raise GuardError("run_target_not_found")
        return max(pool, key=lambda x: _recency_key(x[1], x[2]))[0].resolve()

    exact_id_entry = None
    task_entries = []
    hex_prefix_entries = []
    prefix_match = re.fullmatch(r"[0-9a-f]{8,32}", target)
    for d, res, mtime_ns in entries:
        if d.name == target:
            exact_id_entry = (d, res, mtime_ns)
        if res.get("task_id") == target:
            task_entries.append((d, res, mtime_ns))
        if (
            prefix_match
            and re.fullmatch(r"[0-9a-f]{32}", d.name)
            and d.name.startswith(target)
            and res.get("status") != "configuration_verified_no_model_call"
        ):
            hex_prefix_entries.append((d, res, mtime_ns))
    non_check_task = [
        e for e in task_entries if e[1].get("status") != "configuration_verified_no_model_call"
    ]
    check_only_task = [
        e for e in task_entries if e[1].get("status") == "configuration_verified_no_model_call"
    ]
    id_pool = []
    if exact_id_entry is not None and not (
        exact_id_entry[1].get("status") == "configuration_verified_no_model_call"
        and non_check_task
    ):
        id_pool.append(exact_id_entry)
    for e in hex_prefix_entries:
        if e not in id_pool:
            id_pool.append(e)
    real_task = [e for e in non_check_task if not _is_ephemeral_test_run(e[1])]
    real_id = [e for e in id_pool if not _is_ephemeral_test_run(e[1])]
    if real_task or real_id:
        non_check_task = real_task
        id_pool = real_id
    if non_check_task and any(e[1].get("task_id") != target for e in id_pool):
        raise GuardError("ambiguous_run_target")
    if non_check_task:
        return max(non_check_task, key=lambda e: _recency_key(e[1], e[2]))[0].resolve()
    if check_only_task and exact_id_entry is None:
        raise GuardError("run_target_not_found")
    if exact_id_entry is not None:
        return exact_id_entry[0].resolve()
    if len(id_pool) == 1:
        return id_pool[0][0].resolve()
    if len(id_pool) > 1:
        raise GuardError("ambiguous_run_target")
    raise GuardError("run_target_not_found")


def search_run_transcript(
    messages: Sequence[dict],
    query: str,
    *,
    top_k: int = 5,
    neighbor_window: int = 1,
) -> list[dict]:
    """Search a run transcript for ``query`` with neighbor-window expansion.

    Direct hits are selected by a BM25-lite IDF-weighted TF score over rare
    tokens (case-insensitive, stdlib-only). Up to ``top_k`` direct hits are
    returned; each hit is expanded by ``±neighbor_window`` adjacent indices
    without consuming the ``top_k`` budget. The result is sorted strictly by
    ``turn_index`` ascending, with each message annotated ``turn_index`` and
    ``is_direct_hit``.
    """
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    n = len(msgs)
    if n == 0:
        return []

    # Assign turn_index (explicit int beats positional index).
    turn_indices: list[int] = []
    for idx, msg in enumerate(msgs):
        explicit = msg.get("turn_index")
        turn_indices.append(explicit if isinstance(explicit, int) and not isinstance(explicit, bool) else idx)

    texts = [_transcript_message_text(m) for m in msgs]
    doc_tokens = [_TOKEN_RE.findall(t.lower()) for t in texts]

    # Document frequency for IDF weighting.
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        df.update(set(toks))

    query_tokens = _TOKEN_RE.findall(str(query or "").lower())
    if not query_tokens:
        return []

    def idf(token: str) -> float:
        # Rare tokens dominate; unseen tokens score highest.
        return math.log(1.0 + (n + 1.0) / (1.0 + df.get(token, 0)))

    # BM25-lite length normalization: shorter documents with the same term
    # frequency score higher, so a concise exact match beats a bloated one.
    avgdl = (sum(len(toks) for toks in doc_tokens) / n) if n else 0.0
    k1 = 1.2
    b = 0.75

    scores: list[float] = []
    for toks in doc_tokens:
        tf: Counter[str] = Counter(toks)
        dl = len(toks)
        norm = 1.0 - b + b * (dl / avgdl if avgdl > 0 else 0.0)
        score = 0.0
        for token in set(query_tokens):
            count = tf.get(token, 0)
            if count > 0:
                denom = count + k1 * norm
                score += idf(token) * (count * (k1 + 1.0) / denom if denom > 0 else 0.0)
        scores.append(score)

    # Direct hits: top_k highest-scoring messages with score > 0.
    hit_indices = [
        idx for idx, score in enumerate(scores) if score > 0.0
    ]
    hit_indices.sort(key=lambda idx: (-scores[idx], idx))
    direct = set(hit_indices[:max(0, top_k)])

    # Neighbor expansion — never reduces the top_k direct-hit budget.
    window = max(0, int(neighbor_window))
    selected: set[int] = set(direct)
    for idx in list(direct):
        for delta in range(-window, window + 1):
            neighbor = idx + delta
            if 0 <= neighbor < n:
                selected.add(neighbor)

    results: list[dict] = []
    for idx in sorted(selected, key=lambda i: turn_indices[i]):
        out = dict(msgs[idx])
        out["turn_index"] = turn_indices[idx]
        out["is_direct_hit"] = idx in direct
        results.append(out)
    return results


def _doctor_active_entries(section) -> list[tuple[str | None, dict]]:
    """Normalize a provider-health section into ``(name, entry)`` pairs."""
    pairs: list[tuple[str | None, dict]] = []
    if isinstance(section, dict):
        for name, entry in section.items():
            if isinstance(entry, dict):
                pairs.append((str(name), entry))
            elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
                pairs.append((str(name), {"expiry": float(entry)}))
    elif isinstance(section, list):
        for entry in section:
            if isinstance(entry, dict):
                name = entry.get("provider") or entry.get("model") or entry.get("name")
                pairs.append((str(name) if name else None, entry))
    return pairs


def _doctor_expiry(entry: dict) -> float | None:
    for key in ("expiry", "expires_at", "until", "expires"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


# Statuses that count as a verified, shippable run for provenance output.
_VERIFIED_STATUSES = PASS_STATUSES | frozenset({"salvaged", "repaired"})


def _doctor_percentile(values: Sequence[float], pct: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    rank = int(round(pct / 100.0 * len(vals))) - 1
    rank = max(0, min(len(vals) - 1, rank))
    return round(vals[rank], 4)


def _doctor_provider_health(state_path: Path, now_ts: float) -> dict:
    """Read ``provider_health.json`` directly for active pins and degradations."""
    result: dict = {"path": str(state_path), "sticky": [], "degraded": []}
    if not state_path.is_file():
        return result
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return result
    if not isinstance(data, dict):
        return result
    sections = (
        ("sticky", ("sticky", "sticky_pins", "pins")),
        ("degraded", ("degraded", "degraded_providers", "degradations")),
    )
    for label, keys in sections:
        seen: set[int] = set()
        for key in keys:
            section = data.get(key)
            if section is None:
                continue
            for name, entry in _doctor_active_entries(section):
                expiry = _doctor_expiry(entry)
                if expiry is None or expiry <= now_ts:
                    continue
                if id(entry) in seen:
                    continue
                seen.add(id(entry))
                item = dict(entry)
                item["name"] = name or entry.get("provider") or entry.get("model")
                item["ttl_remaining_s"] = round(expiry - now_ts, 3)
                result[label].append(item)
    return result


def _doctor_provider_latency(state_dir: Path, now_ts: float, days: int) -> list[dict]:
    """Aggregate LLM span durations from ``requests.json`` proxy telemetry."""
    cutoff = now_ts - days * 86400.0
    buckets: dict[tuple[str, str], list[float]] = {}
    runs_dir = state_dir / "runs"
    if not runs_dir.is_dir():
        return []
    for ledger_path in runs_dir.glob("*/requests.json"):
        try:
            if ledger_path.parent.stat().st_mtime < cutoff:
                continue
            payload = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        proxy = payload.get("proxy") if isinstance(payload.get("proxy"), dict) else {}
        spans = proxy.get("spans") or payload.get("spans") or []
        if not isinstance(spans, list):
            continue
        for span in spans:
            if not isinstance(span, dict):
                continue
            attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
            if attrs.get("openinference.span.kind") != "LLM":
                continue
            model = attrs.get("llm.model_name") or attrs.get("model") or span.get("model") or "unknown"
            provider = attrs.get("llm.provider") or attrs.get("provider") or span.get("provider") or "unknown"
            duration = None
            for source in (span, attrs):
                for key in ("duration_ms", "latency_ms"):
                    value = source.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        duration = float(value) / 1000.0
                        break
                if duration is not None:
                    break
            if duration is None:
                for source in (span, attrs):
                    for key in ("duration_s", "latency_s", "elapsed_s"):
                        value = source.get(key)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            duration = float(value)
                            break
                    if duration is not None:
                        break
            if duration is None:
                start_ns = span.get("start_time_ns")
                end_ns = span.get("end_time_ns")
                if isinstance(start_ns, (int, float)) and isinstance(end_ns, (int, float)):
                    duration = (float(end_ns) - float(start_ns)) / 1e9
                else:
                    start = span.get("start_time")
                    end = span.get("end_time")
                    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                        duration = float(end) - float(start)
            if duration is None or duration < 0:
                continue
            buckets.setdefault((str(model), str(provider)), []).append(duration)
    rows = []
    for (model, provider), durations in buckets.items():
        rows.append(
            {
                "model": model,
                "provider": provider,
                "calls": len(durations),
                "p50_s": _doctor_percentile(durations, 50),
                "p90_s": _doctor_percentile(durations, 90),
                "p99_s": _doctor_percentile(durations, 99),
                "slow_60s_calls": sum(1 for d in durations if d >= 60.0),
            }
        )
    rows.sort(key=lambda row: (-row["calls"], row["provider"], row["model"]))
    return rows


def _doctor_daily_trend(state_dir: Path, days: int, now_ts: float) -> list[dict]:
    """Aggregate non-command runs per UTC date over the lookback window."""
    days_map: dict[str, dict] = {}
    for run_dir, result in _iter_run_records(state_dir, days=days, now=now_ts):
        if result.get("mode") == "command":
            continue
        ts = result.get("finished_at") or result.get("started_at")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            try:
                ts = run_dir.stat().st_mtime
            except OSError:
                ts = now_ts
        day = time.strftime("%Y-%m-%d", time.gmtime(float(ts)))
        bucket = days_map.setdefault(
            day,
            {
                "date": day,
                "runs": 0,
                "passed": 0,
                "pass_rate_pct": 0.0,
                "salvaged": 0,
                "worker_timeouts": 0,
                "cost_usd": 0.0,
            },
        )
        bucket["runs"] += 1
        if result.get("status") in _RESOLVED_STATUSES:
            bucket["passed"] += 1
        if result.get("salvaged") or result.get("status") == "salvaged":
            bucket["salvaged"] += 1
        if result.get("worker_timeout") or result.get("reason") == "worker_timeout":
            bucket["worker_timeouts"] += 1
        cost = result.get("cost")
        if not isinstance(cost, (int, float)) or isinstance(cost, bool):
            cost = result.get("observed_cost") or 0.0
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            bucket["cost_usd"] += float(cost)
    rows = []
    for bucket in days_map.values():
        bucket["pass_rate_pct"] = round(
            100.0 * bucket["passed"] / bucket["runs"], 2
        ) if bucket["runs"] else 0.0
        bucket["cost_usd"] = round(bucket["cost_usd"], 6)
        rows.append(bucket)
    rows.sort(key=lambda row: row["date"])
    return rows


def _doctor_pid_alive(pid) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def _doctor_unsettled(state_dir: Path, fix_unsettled: bool) -> tuple[list[str], list[str]]:
    """Find (and optionally settle) runs whose prior cost was never reconciled."""
    from harness.finops import resolved_cost
    from harness.proxy import GuardError

    unsettled: list[str] = []
    settled: list[str] = []
    runs_dir = state_dir / "runs"
    if not runs_dir.is_dir():
        return unsettled, settled
    wt_root = state_dir / "worktrees"
    worktree_names = (
        {entry.name for entry in wt_root.iterdir() if entry.is_dir()}
        if wt_root.is_dir()
        else set()
    )
    for res_path in sorted(runs_dir.glob("*/result.json")):
        # Worktree-linked runs are handled by the orphaned-worktree queue; do
        # not double-report or settle them from the cost hygiene scan.
        if res_path.parent.name in worktree_names:
            continue
        try:
            result = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(result, dict):
            continue
        try:
            resolved_cost(res_path, result)
            continue
        except GuardError as exc:
            if str(exc) != "prior_cost_unknown_reconcile_before_retry":
                continue
        except (OSError, ValueError):
            continue
        name = res_path.parent.name
        unsettled.append(name)
        if fix_unsettled:
            from harness.finops import settle_unsettled_run_for_operator

            settle_unsettled_run_for_operator(
                res_path.parent,
                verified_by="harness_doctor",
                mapping_source="doctor_fix_unsettled",
                state=state_dir,
            )
            settled.append(name)
    return unsettled, settled


def _doctor_worktrees(state_dir: Path, prune_worktrees: bool):
    orphaned: list[str] = []
    pruned: list[str] = []
    wt_root = state_dir / "worktrees"
    if not wt_root.is_dir():
        return orphaned, pruned
    for wt_path in sorted(p for p in wt_root.iterdir() if p.is_dir()):
        res_path = state_dir / "runs" / wt_path.name / "result.json"
        pid = None
        try:
            result = json.loads(res_path.read_text(encoding="utf-8"))
            if isinstance(result, dict):
                pid = result.get("supervisor_pid")
        except (OSError, ValueError):
            pid = None
        if _doctor_pid_alive(pid):
            continue
        orphaned.append(str(wt_path))
        if prune_worktrees:
            shutil.rmtree(wt_path, ignore_errors=True)
            pruned.append(str(wt_path))
    return orphaned, pruned


def _doctor_resumable(state_dir: Path) -> list[dict]:
    """Up to five most recent blocked tasks whose latest run is blocked."""
    latest: dict[str, tuple[float, Path, dict]] = {}
    for run_dir, result in _iter_run_records(state_dir):
        task_id = result.get("task_id")
        if not task_id:
            continue
        try:
            mtime = run_dir.stat().st_mtime
        except OSError:
            mtime = 0.0
        current = latest.get(str(task_id))
        if current is None or mtime >= current[0]:
            latest[str(task_id)] = (mtime, run_dir, result)
    blocked = [
        (mtime, run_dir, result)
        for mtime, run_dir, result in latest.values()
        if result.get("status") == "blocked"
    ]
    blocked.sort(key=lambda entry: entry[0], reverse=True)
    rows = []
    for _, run_dir, result in blocked[:5]:
        task_id = str(result.get("task_id"))
        rows.append(
            {
                "task_id": task_id,
                "run_id": run_dir.name,
                "reason": result.get("reason"),
                "suggested_command": f"harness resume {task_id} --escalate",
            }
        )
    return rows


def run_doctor(
    state_dir: str | Path,
    *,
    days: int = 3,
    fix_unsettled: bool = False,
    prune_worktrees: bool = False,
    now: float | None = None,
) -> dict:
    """Collect canary, SLO, provider, hygiene, and resumable-task health."""
    state_path = Path(state_dir)
    now_ts = time.time() if now is None else float(now)

    canary_path = state_path / "opencode_canary.json"
    canary: dict = {"present": canary_path.is_file()}
    if canary["present"]:
        try:
            raw_canary = json.loads(canary_path.read_text(encoding="utf-8"))
            if isinstance(raw_canary, dict):
                canary.update(raw_canary)
        except (OSError, ValueError):
            canary["reason"] = "unreadable_canary"

    rolling_slo = compute_rolling_slo_health(state_path, now=now_ts)
    daily_trend = _doctor_daily_trend(state_path, days, now_ts)
    provider_health = _doctor_provider_health(state_path / "provider_health.json", now_ts)
    provider_latency = _doctor_provider_latency(state_path, now_ts, days)
    unsettled, settled = _doctor_unsettled(state_path, fix_unsettled)
    orphaned, pruned = _doctor_worktrees(state_path, prune_worktrees)
    resumable = _doctor_resumable(state_path)

    return {
        "state_dir": str(state_path),
        "days": days,
        "generated_at": now_ts,
        "canary": canary,
        "rolling_slo": rolling_slo,
        "daily_trend": daily_trend,
        "provider_health": provider_health,
        "provider_latency": provider_latency,
        "unsettled_runs": unsettled,
        "settled_runs": settled,
        "orphaned_worktrees": orphaned,
        "pruned_worktrees": pruned,
        "resumable_tasks": resumable,
    }


def format_doctor_markdown(report_data: dict) -> str:
    """Render a doctor report dict as operator-facing Markdown."""
    data = report_data if isinstance(report_data, dict) else {}
    lines = ["# Harness Health Doctor", ""]

    canary = data.get("canary") if isinstance(data.get("canary"), dict) else {}
    lines.append("## Canary")
    if not canary or not canary.get("present"):
        lines.append("- Status: missing (`opencode_canary.json` not found)")
    else:
        ok = canary.get("ok")
        lines.append(f"- Status: {'ok' if ok else 'FAILED'}")
        if canary.get("cli_version") is not None:
            lines.append(f"- CLI version: {canary.get('cli_version')}")
        if canary.get("plugin_hash") is not None:
            lines.append(f"- Plugin hash: {canary.get('plugin_hash')}")
        if canary.get("syntax_hook_verified") is not None:
            lines.append(
                f"- Syntax hook verified: {bool(canary.get('syntax_hook_verified'))}"
            )
        if canary.get("reason"):
            lines.append(f"- Reason: {canary.get('reason')}")
    lines.append("")

    slo = data.get("rolling_slo") if isinstance(data.get("rolling_slo"), dict) else {}
    lines.append("## Rolling SLO")
    if not slo:
        lines.append("- No SLO data")
    else:
        for key in ("status", "samples", "clean_first_pass_rate", "pass_rate",
                    "salvage_rate", "zero_edit_rate"):
            if key in slo:
                lines.append(f"- {key.replace('_', ' ').title()}: {slo[key]}")
        warnings = slo.get("warnings")
        if isinstance(warnings, list) and warnings:
            for warning in warnings:
                lines.append(f"- WARNING: {warning}")
    lines.append("")

    lines.append("## Daily Trend")
    trend = data.get("daily_trend") or []
    if not isinstance(trend, list) or not trend:
        lines.append("- No runs in window")
    else:
        lines.append(
            "| Date | Runs | Passed | Pass Rate | Salvaged | Worker Timeouts | Cost USD |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in trend:
            lines.append(
                "| {date} | {runs} | {passed} | {pass_rate_pct}% | {salvaged} | "
                "{worker_timeouts} | {cost_usd} |".format(**row)
            )
    lines.append("")

    health = data.get("provider_health") if isinstance(data.get("provider_health"), dict) else {}
    lines.append("## Provider Health & Latency")
    sticky = health.get("sticky") or []
    degraded = health.get("degraded") or []
    if not sticky and not degraded:
        lines.append("- No active pins or degradations")
    for item in sticky:
        sname = item.get('name') or item.get('provider')
        sprov = item.get('provider')
        label = f"{sname} -> {sprov}" if (sprov and sprov != sname) else sname
        lines.append(
            f"- Sticky: {label} "
            f"(ttl {item.get('ttl_remaining_s')}s)"
        )
    for item in degraded:
        lines.append(
            f"- Degraded: {item.get('name') or item.get('provider')} "
            f"(ttl {item.get('ttl_remaining_s')}s)"
        )
    latency = data.get("provider_latency") or []
    if isinstance(latency, list) and latency:
        lines.append("")
        lines.append("| Model | Provider | Calls | p50 s | p90 s | p99 s | Slow >=60s |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in latency:
            lines.append(
                "| {model} | {provider} | {calls} | {p50_s} | {p90_s} | {p99_s} | "
                "{slow_60s_calls} |".format(**row)
            )
    lines.append("")

    lines.append("## Hygiene & Next Actions")
    unsettled = data.get("unsettled_runs") or []
    settled = data.get("settled_runs") or []
    orphaned = data.get("orphaned_worktrees") or []
    pruned = data.get("pruned_worktrees") or []
    resumable = data.get("resumable_tasks") or []
    if unsettled:
        lines.append(
            f"- Unsettled runs: {len(unsettled)} ({', '.join(str(x) for x in unsettled)})"
        )
    else:
        lines.append("- Unsettled runs: 0")
    if settled:
        lines.append(f"- Settled by doctor: {', '.join(str(x) for x in settled)}")
    if orphaned:
        lines.append(
            f"- Orphaned worktrees: {len(orphaned)} ({', '.join(str(x) for x in orphaned)})"
        )
    else:
        lines.append("- Orphaned worktrees: 0")
    if pruned:
        lines.append(f"- Pruned worktrees: {', '.join(str(x) for x in pruned)}")
    if resumable:
        lines.append("")
        lines.append("### Resumable Tasks")
        for row in resumable:
            lines.append(
                f"- `{row.get('task_id')}` ({row.get('reason') or 'blocked'}): "
                f"`{row.get('suggested_command')}`"
            )
    return "\n".join(lines).rstrip() + "\n"


def _provenance_trailers(run_id: str, task_id: str, models: Sequence[str],
                         steps, cost: float) -> dict:
    return {
        "Harness-Run": f"{run_id} ({task_id})",
        "Harness-Model": ", ".join(models) if models else "unknown",
        "Harness-Steps": str(steps if steps is not None else 0),
        "Harness-Cost-USD": f"{float(cost):.4f}",
        "Harness-Validation": "exit 0",
    }


def _provenance_markdown(payload: dict) -> str:
    lines = ["# Run Provenance", ""]
    lines.append(f"- Run: {payload.get('run_id')}")
    lines.append(f"- Task: {payload.get('task_id')}")
    lines.append(f"- Status: {payload.get('status')}")
    lines.append(f"- Models: {', '.join(payload.get('models') or []) or 'unknown'}")
    lines.append(f"- Steps: {payload.get('steps')}")
    lines.append(f"- Cost USD: {payload.get('cost_usd')}")
    lines.append("")
    lines.append("## Changed Files")
    changed = payload.get("changed_files") or []
    if changed:
        for path in changed:
            lines.append(f"- {path}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("## Trailers")
    for key, value in (payload.get("trailers") or {}).items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines).rstrip() + "\n"


def format_run_provenance(
    state_dir: str | Path,
    target: str | Path | None = "@latest",
    *,
    plan_id: str | None = None,
    as_json: bool = False,
) -> str | dict:
    """Describe a verified run (or plan) as reviewable provenance and trailers."""
    from harness.proxy import GuardError

    state_path = Path(state_dir)
    if plan_id is not None:
        plan_path = state_path / "plans" / f"{plan_id}.json"
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise GuardError("plan_not_found") from None
        if not isinstance(plan_data, dict):
            raise GuardError("plan_not_found")
        if plan_data.get("status") != "succeeded":
            raise GuardError("unverified_run_cannot_ship")
        changed: set[str] = set()
        models: list[str] = []
        total_steps = 0
        total_cost = 0.0
        nodes = plan_data.get("nodes") or []
        if isinstance(nodes, dict):
            nodes = list(nodes.values())
        for node in nodes:
            if not isinstance(node, dict):
                continue
            for path in node.get("changed_files") or node.get("files") or []:
                changed.add(str(path))
            before = node.get("hashes_before")
            after = node.get("hashes_after")
            if isinstance(after, dict):
                base = before if isinstance(before, dict) else {}
                for path, digest in after.items():
                    if digest != base.get(path):
                        changed.add(str(path))
            model = node.get("model")
            if isinstance(model, str) and model and model not in models:
                models.append(model)
            steps = node.get("steps")
            if isinstance(steps, int) and not isinstance(steps, bool):
                total_steps += steps
            cost = node.get("cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                total_cost += float(cost)
        if isinstance(plan_data.get("total_steps"), int):
            total_steps = plan_data["total_steps"]
        if isinstance(plan_data.get("total_cost"), (int, float)):
            total_cost = float(plan_data["total_cost"])
        for model in plan_data.get("models") or []:
            if isinstance(model, str) and model and model not in models:
                models.append(model)
        payload = {
            "run_id": plan_id,
            "task_id": plan_data.get("task_id") or plan_id,
            "status": plan_data.get("status"),
            "models": models,
            "steps": total_steps,
            "cost_usd": round(total_cost, 6),
            "changed_files": sorted(changed),
            "trailers": _provenance_trailers(
                plan_id, str(plan_data.get("task_id") or plan_id), models,
                total_steps, total_cost),
        }
        return payload if as_json else _provenance_markdown(payload)

    run_dir = resolve_run_target(state_path, target)
    try:
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise GuardError("run_target_not_found") from None
    if not isinstance(result, dict) or result.get("status") not in _RESOLVED_STATUSES:
        raise GuardError("unverified_run_cannot_ship")

    before = result.get("hashes_before") if isinstance(result.get("hashes_before"), dict) else {}
    after = result.get("hashes_after") if isinstance(result.get("hashes_after"), dict) else {}
    changed_files = sorted(
        path for path, digest in after.items() if digest != before.get(path)
    )

    models: list[str] = []
    raw_models = result.get("models")
    if isinstance(raw_models, list):
        models = [str(m) for m in raw_models if m]
    if not models:
        model = result.get("model")
        if isinstance(model, str) and model:
            models = [model]
    steps = result.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool):
        steps = result.get("total_steps")
    if not isinstance(steps, int) or isinstance(steps, bool):
        steps = 0

    cost = result.get("cost")
    if not isinstance(cost, (int, float)) or isinstance(cost, bool):
        cost = None
    if cost is None:
        reconciliation = run_dir / "billing-reconciliation.json"
        if reconciliation.is_file():
            try:
                recon = json.loads(reconciliation.read_text(encoding="utf-8"))
                value = recon.get("cost") if isinstance(recon, dict) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    cost = float(value)
            except (OSError, ValueError):
                pass
    if cost is None:
        observed = result.get("observed_cost")
        cost = float(observed) if isinstance(observed, (int, float)) and not isinstance(observed, bool) else 0.0

    run_id = run_dir.name
    task_id = str(result.get("task_id") or run_id)
    payload = {
        "run_id": run_id,
        "task_id": task_id,
        "status": result.get("status"),
        "models": models,
        "steps": steps,
        "cost_usd": round(float(cost), 6),
        "changed_files": changed_files,
        "trailers": _provenance_trailers(run_id, task_id, models, steps, float(cost)),
    }
    return payload if as_json else _provenance_markdown(payload)
