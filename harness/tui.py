"""Interactive Tenet-style terminal UI and HTML report helpers for Agent Harness.

Follows the exact UX contract of Tenet CLI 2.0:
- Orthogonal ``effective_interactive`` gate (auto-disables on ``--json``, ``--yes``,
  ``--non-interactive``, ``PYTEST_CURRENT_TEST``, or non-TTY pipes).
- Uses ``rich`` tables/markup automatically when installed, with a zero-dependency
  Unicode box-drawing + ANSI fallback so bare ``uvx`` runs stay dependency-free.
- In-memory HTML report generation (writes to disk only when explicitly requested).
"""

from __future__ import annotations

import html
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

try:
    from rich.console import Console as _RichConsole
    from rich.markup import escape as _rich_escape
    from rich.table import Table as _RichTable

    _HAS_RICH = True
except ImportError:  # pragma: no cover - zero-dep stdlib fallback
    _RichConsole = None  # type: ignore[assignment]
    _RichTable = None  # type: ignore[assignment]
    _HAS_RICH = False


def effective_interactive(
    *,
    interactive: bool | None = None,
    non_interactive: bool = False,
    yes: bool = False,
    json_output: bool = False,
    stdin: Any = None,
    stdout: Any = None,
) -> bool:
    """Orthogonal TTY gate matching Tenet CLI 2.0."""
    if interactive is not None:
        return bool(interactive)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    in_tty = bool(getattr(in_stream, "isatty", lambda: False)())
    out_tty = bool(getattr(out_stream, "isatty", lambda: False)())
    return bool(
        not non_interactive
        and not yes
        and not json_output
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and in_tty
        and out_tty
    )


def _fmt_num(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None or isinstance(value, bool):
        return "-"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "-"


def emit_stderr_status(message: str, *, json_output: bool = False, stream: Any = None) -> None:
    """Emit progress notice to stderr while staying completely silent under --json."""
    if json_output:
        return
    err = sys.stderr if stream is None else stream
    is_tty = bool(getattr(err, "isatty", lambda: False)())
    prefix = "\033[1;36m▸\033[0m " if is_tty else "> "
    err.write(f"{prefix}{message}\n")
    err.flush()


def render_box_table(
    title: str,
    columns: Sequence[tuple[str, str]],
    rows: Sequence[Sequence[str]],
    *,
    stream: Any = None,
    prefer_rich: bool = True,
) -> None:
    """Render a bordered table via Rich (if available) or stdlib Unicode box-drawing."""
    out = sys.stdout if stream is None else stream
    is_tty = bool(getattr(out, "isatty", lambda: False)())
    if prefer_rich and _HAS_RICH and _RichConsole is not None and _RichTable is not None:
        console = _RichConsole(file=out, force_terminal=is_tty, highlight=False)
        table = _RichTable(title=title)
        for col_name, align in columns:
            table.add_column(col_name, justify="right" if align == "right" else "left")
        for row in rows:
            table.add_row(*[_rich_escape(str(cell)) for cell in row])
        console.print(table)
        return

    widths = [len(name) for name, _ in columns]
    str_rows = [[str(c) for c in row] for row in rows]
    for row in str_rows:
        for idx, cell in enumerate(row[: len(widths)]):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for idx, (cell, (_, align)) in enumerate(zip(cells, columns)):
            w = widths[idx]
            parts.append(cell.rjust(w) if align == "right" else cell.ljust(w))
        return "│ " + " │ ".join(parts) + " │"

    top = "╭─" + "─┬─".join("─" * w for w in widths) + "─╮"
    mid = "├─" + "─┼─".join("─" * w for w in widths) + "─┤"
    bot = "╰─" + "─┴─".join("─" * w for w in widths) + "─╯"
    hdr = f"\033[1m{title}\033[0m" if is_tty else title
    out.write(f"\n  {hdr}\n{top}\n")
    out.write(_fmt_row([name for name, _ in columns]) + "\n")
    out.write(mid + "\n")
    for row in str_rows:
        out.write(_fmt_row(row) + "\n")
    out.write(bot + "\n")
    out.flush()


def render_color_diff(patch_text: str, *, stream: Any = None) -> None:
    """Print unified diff with ANSI +/- coloring when attached to a TTY."""
    out = sys.stdout if stream is None else stream
    if not patch_text.strip():
        out.write("(empty diff)\n")
        return
    if not bool(getattr(out, "isatty", lambda: False)()):
        out.write(patch_text if patch_text.endswith("\n") else patch_text + "\n")
        return
    for line in patch_text.splitlines():
        if line.startswith(("+++", "---")):
            out.write(f"\033[1m{line}\033[0m\n")
        elif line.startswith("+"):
            out.write(f"\033[32m{line}\033[0m\n")
        elif line.startswith("-"):
            out.write(f"\033[31m{line}\033[0m\n")
        elif line.startswith("@@"):
            out.write(f"\033[36m{line}\033[0m\n")
        else:
            out.write(line + "\n")
    out.flush()


def collect_recent_runs(state_dir: str | Path, *, limit: int = 8) -> list[dict[str, Any]]:
    """Fetch the most recent non-ephemeral model runs using StateRunIndex."""
    from harness.report import StateRunIndex

    state = Path(state_dir)
    index = StateRunIndex(state)
    index.sync()
    rows = index.rows(
        where=(
            "run_id IS NOT NULL AND corrupt_reason IS NULL AND is_ephemeral = 0 AND "
            "(status IS NULL OR status != 'configuration_verified_no_model_call')"
        ),
        order="COALESCE(started_at, 0) DESC, dir_mtime_ns DESC",
    )
    items: list[dict[str, Any]] = []
    for row in rows[: max(1, int(limit))]:
        cost = row["cost"] if row["cost"] is not None else row["observed_cost"]
        items.append(
            {
                "run_id": str(row["run_id"]),
                "task_id": str(row["task_id"] or "-"),
                "model": str(row["model"] or "-").replace("openrouter/", ""),
                "status": str(row["status"] or "-"),
                "reason": str(row["reason"] or ""),
                "steps": row["steps"],
                "duration_seconds": row["duration_seconds"],
                "cost": cost,
            }
        )
    return items


def render_harness_report_html(
    doctor_data: dict[str, Any],
    recent_runs: Sequence[dict[str, Any]],
) -> str:
    """Return a self-contained HTML report string without touching the filesystem."""
    slo = doctor_data.get("rolling_slo") or {}
    lat_rows = []
    for item in doctor_data.get("provider_latency") or ():
        lat_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('model', '-')))}</td>"
            f"<td>{html.escape(str(item.get('provider', '-')))}</td>"
            f"<td>{int(item.get('calls', 0))}</td>"
            f"<td>{html.escape(_fmt_num(item.get('p50_s'), 2, 's'))}</td>"
            f"<td>{html.escape(_fmt_num(item.get('p90_s'), 2, 's'))}</td>"
            f"<td>{html.escape(_fmt_num(item.get('p99_s'), 2, 's'))}</td>"
            f"<td>{int(item.get('slow_calls', 0))}</td>"
            "</tr>"
        )
    run_rows = []
    for run in recent_runs:
        passed = run.get("status") in ("validation_passed_review_required", "patch_ready_review_required")
        cls = ' class="passed"' if passed else (' class="blocked"' if run.get("status") == "blocked" else "")
        status_label = "passed" if passed else (run.get("reason") or str(run.get("status") or "-"))
        run_rows.append(
            f"<tr{cls}>"
            f"<td><code>{html.escape(str(run.get('run_id', ''))[:8])}</code></td>"
            f"<td>{html.escape(str(run.get('task_id', '-')))}</td>"
            f"<td>{html.escape(str(run.get('model', '-')))}</td>"
            f"<td>{html.escape(status_label)}</td>"
            f"<td>{html.escape(str(run.get('steps') if run.get('steps') is not None else '-'))}</td>"
            f"<td>{html.escape(_fmt_num(run.get('duration_seconds'), 1, 's'))}</td>"
            f"<td>${html.escape(_fmt_num(run.get('cost'), 4))}</td>"
            "</tr>"
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<title>Agent Harness Telemetry Report</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;margin:2rem;color:#111;}"
        "table{border-collapse:collapse;margin-bottom:1.5rem;width:100%;max-width:980px;}"
        "th,td{border:1px solid #ccc;padding:.4rem .65rem;text-align:left;font-size:.9rem;}"
        "th{background:#f5f6f8;}tr.passed{background:#e8f5e9;}tr.blocked{background:#ffebee;}"
        "code{font-family:ui-monospace,monospace;}</style></head><body>"
        "<h1>Agent Harness Report</h1>"
        f"<p><strong>SLO Status:</strong> {html.escape(str(slo.get('status', 'unknown')))} &middot; "
        f"<strong>Overall Pass Rate (last {int(slo.get('window', 25))}):</strong> "
        f"{html.escape(_fmt_num(float(slo.get('overall_pass_rate', 0.0)) * 100, 1, '%'))} &middot; "
        f"<strong>Clean First-Pass:</strong> "
        f"{html.escape(_fmt_num(float(slo.get('clean_first_pass_rate', 0.0)) * 100, 1, '%'))}</p>"
        "<h2>Provider Latency (OpenRouter)</h2>"
        "<table><thead><tr><th>Model</th><th>Provider</th><th>Calls</th>"
        "<th>p50</th><th>p90</th><th>p99</th><th>Slow &ge;60s</th></tr></thead>"
        f"<tbody>{''.join(lat_rows) or '<tr><td colspan=7>No calls recorded</td></tr>'}</tbody></table>"
        "<h2>Recent Supervised Runs</h2>"
        "<table><thead><tr><th>Run</th><th>Task</th><th>Model</th>"
        "<th>Outcome</th><th>Steps</th><th>Duration</th><th>Cost</th></tr></thead>"
        f"<tbody>{''.join(run_rows) or '<tr><td colspan=7>No runs recorded</td></tr>'}</tbody></table>"
        "</body></html>"
    )


def render_cockpit_tables(
    doctor_data: dict[str, Any],
    recent_runs: Sequence[dict[str, Any]],
    *,
    selected_index: int | None = None,
    stream: Any = None,
) -> None:
    """Render SLO summary banner, provider latency table, and recent runs table."""
    out = sys.stdout if stream is None else stream
    slo = doctor_data.get("rolling_slo") or {}
    canary = doctor_data.get("canary") or {}
    canary_lbl = "ok" if canary.get("ok") else ("uninitialized" if not canary.get("present") else "failed")
    overall_pct = float(slo.get("overall_pass_rate", 0.0)) * 100.0
    clean_pct = float(slo.get("clean_first_pass_rate", 0.0)) * 100.0
    out.write(
        f"Harness Control Plane  |  Canary: {canary_lbl}  |  "
        f"SLO: {slo.get('status', 'unknown')} (Pass {overall_pct:.0f}% · Clean@1 {clean_pct:.0f}%)\n"
    )

    lat_items = list(doctor_data.get("provider_latency") or ())
    if lat_items:
        lat_rows = [
            (
                str(item.get("model", "-")),
                str(item.get("provider", "-")),
                str(int(item.get("calls", 0))),
                _fmt_num(item.get("p50_s"), 2, "s"),
                _fmt_num(item.get("p90_s"), 2, "s"),
                _fmt_num(item.get("p99_s"), 2, "s"),
                str(int(item.get("slow_calls", 0))),
            )
            for item in lat_items[:8]
        ]
        render_box_table(
            "OpenRouter Provider Latency",
            (
                ("Model", "left"),
                ("Provider", "left"),
                ("Calls", "right"),
                ("p50", "right"),
                ("p90", "right"),
                ("p99", "right"),
                ("Slow >=60s", "right"),
            ),
            lat_rows,
            stream=out,
        )

    if recent_runs:
        run_rows = []
        for idx, run in enumerate(recent_runs):
            marker = " *" if selected_index is not None and idx == selected_index else ""
            status = run.get("status", "")
            if status in ("validation_passed_review_required", "patch_ready_review_required"):
                outcome = "passed"
            elif status == "blocked":
                outcome = f"blocked:{run.get('reason') or 'unknown'}"
            else:
                outcome = str(status or "-")
            run_rows.append(
                (
                    f"{idx + 1}{marker}",
                    str(run.get("run_id", ""))[:8],
                    str(run.get("task_id", "-"))[:34],
                    str(run.get("model", "-")),
                    outcome[:28],
                    str(run.get("steps") if run.get("steps") is not None else "-"),
                    _fmt_num(run.get("duration_seconds"), 1, "s"),
                    f"${_fmt_num(run.get('cost'), 4)}" if run.get("cost") is not None else "-",
                )
            )
        render_box_table(
            "Recent Supervised Runs",
            (
                ("#", "right"),
                ("Run", "left"),
                ("Task", "left"),
                ("Model", "left"),
                ("Outcome", "left"),
                ("Steps", "right"),
                ("Time", "right"),
                ("Cost", "right"),
            ),
            run_rows,
            stream=out,
        )


def run_interactive_cockpit(
    state_dir: str | Path,
    *,
    days: int = 3,
    limit: int = 8,
    report_html_path: str | Path | None = None,
    input_fn: Callable[[str], str] | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Interactive Tenet-style cockpit loop for inspecting, diffing, and escalating runs."""
    from harness.proxy import GuardError
    from harness.report import run_doctor
    from harness.sandbox import apply_run_changes, resume_run, revert_run_changes

    out = sys.stdout if stream is None else stream
    ask = input_fn or input
    state = Path(state_dir)
    selected_idx = 0
    buffered_html = ""
    last_action = "none"

    while True:
        doc = run_doctor(state_dir=state, days=days)
        runs = collect_recent_runs(state, limit=limit)
        if runs:
            selected_idx = max(0, min(selected_idx, len(runs) - 1))
        render_cockpit_tables(doc, runs, selected_index=selected_idx if runs else None, stream=out)
        out.write(
            "[1..%d] select run  [d] diff  [e] escalate (GLM-5.3)  "
            "[a] apply patch  [x] revert  [h] html report  [q] quit\n"
            % max(1, len(runs))
        )
        out.flush()
        try:
            choice = (ask("harness> ") or "").strip()
        except (EOFError, KeyboardInterrupt):
            choice = "q"
        lower = choice.lower()

        if lower in ("q", "quit", "exit"):
            html_doc = buffered_html or render_harness_report_html(doc, runs)
            if report_html_path:
                Path(report_html_path).write_text(html_doc, encoding="utf-8")
            return {
                "action": last_action,
                "selected_index": selected_idx,
                "selected_run": runs[selected_idx] if runs else None,
                "report_html": html_doc,
                "buffered_report_html": buffered_html,
            }
        if lower.isdigit() and runs:
            idx = int(lower) - 1
            if 0 <= idx < len(runs):
                selected_idx = idx
                last_action = f"select:{runs[idx]['run_id'][:8]}"
            continue
        if lower == "h":
            buffered_html = render_harness_report_html(doc, runs)
            if report_html_path:
                Path(report_html_path).write_text(buffered_html, encoding="utf-8")
                out.write(f"HTML report written to {report_html_path}\n")
            else:
                out.write("HTML report buffered in memory (no file written).\n")
            last_action = "html_report"
            continue
        if not runs:
            out.write("No runs available in state directory.\n")
            continue

        target_id = runs[selected_idx]["run_id"]
        rdir = state / "runs" / target_id
        if lower == "d":
            patch_path = rdir / "changes.patch"
            patch_txt = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""
            render_color_diff(patch_txt, stream=out)
            last_action = f"diff:{target_id[:8]}"
            continue
        if lower == "e":
            try:
                res = resume_run(target_id, state=state, escalate=True)
                out.write(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
                last_action = f"escalate:{target_id[:8]}"
            except GuardError as exc:
                out.write(f"Escalate blocked: {exc}\n")
            continue
        if lower == "a":
            try:
                res = apply_run_changes(target_id, state=state)
                out.write(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
                last_action = f"apply:{target_id[:8]}"
            except GuardError as exc:
                out.write(f"Apply blocked: {exc}\n")
            continue
        if lower == "x":
            try:
                res = revert_run_changes(target_id, state=state)
                out.write(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
                last_action = f"revert:{target_id[:8]}"
            except GuardError as exc:
                out.write(f"Revert blocked: {exc}\n")
            continue
        out.write("Unknown choice.\n")
