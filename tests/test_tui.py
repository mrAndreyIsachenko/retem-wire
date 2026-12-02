import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from harness import cli
from harness.tui import (
    effective_interactive,
    render_box_table,
    render_color_diff,
    render_harness_report_html,
    run_interactive_cockpit,
)


class _FakeStream(io.StringIO):
    def __init__(self, tty: bool = False):
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class TestTenetStyleTui(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.state = Path(self._td.name) / "state"
        rdir = self.state / "runs" / ("b" * 32)
        rdir.mkdir(parents=True)
        (rdir / "task.json").write_text(
            json.dumps({"task_id": "demo-task", "directory": self._td.name}),
            encoding="utf-8",
        )
        (rdir / "result.json").write_text(
            json.dumps(
                {
                    "task_id": "demo-task",
                    "model": "openrouter/deepseek/deepseek-v4.1-flash-1017",
                    "status": "validation_passed_review_required",
                    "steps": 6,
                    "duration_seconds": 41.2,
                    "cost": 0.0123,
                    "started_at": 1796180000.0,
                }
            ),
            encoding="utf-8",
        )
        (rdir / "changes.patch").write_text(
            "--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
            encoding="utf-8",
        )

    def test_effective_interactive_orthogonality(self) -> None:
        tty_in = _FakeStream(tty=True)
        tty_out = _FakeStream(tty=True)
        pipe_out = _FakeStream(tty=False)
        saved = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            self.assertTrue(effective_interactive(stdin=tty_in, stdout=tty_out))
            self.assertFalse(effective_interactive(stdin=tty_in, stdout=tty_out, yes=True))
            self.assertFalse(effective_interactive(stdin=tty_in, stdout=tty_out, non_interactive=True))
            self.assertFalse(effective_interactive(stdin=tty_in, stdout=tty_out, json_output=True))
            self.assertFalse(effective_interactive(stdin=tty_in, stdout=pipe_out))
            self.assertTrue(effective_interactive(interactive=True, stdin=pipe_out, stdout=pipe_out))
        finally:
            if saved is not None:
                os.environ["PYTEST_CURRENT_TEST"] = saved

    def test_stdlib_box_table_and_color_diff(self) -> None:
        buf = _FakeStream(tty=True)
        render_box_table(
            "Latency",
            (("Model", "left"), ("p90", "right")),
            [("deepseek-v4.1-flash", "12.8s")],
            stream=buf,
            prefer_rich=False,
        )
        rendered = buf.getvalue()
        self.assertIn("╭─", rendered)
        self.assertIn("deepseek-v4.1-flash", rendered)

        diff_buf = _FakeStream(tty=True)
        render_color_diff("--- a/f.py\n+++ b/f.py\n-old\n+new\n", stream=diff_buf)
        self.assertIn("\033[32m+new", diff_buf.getvalue())
        self.assertIn("\033[31m-old", diff_buf.getvalue())

    def test_interactive_cockpit_select_diff_html_and_quit(self) -> None:
        inputs = iter(["1", "d", "h", "q"])
        out = _FakeStream(tty=True)
        summary = run_interactive_cockpit(
            self.state,
            days=30,
            limit=5,
            input_fn=lambda _prompt: next(inputs),
            stream=out,
        )
        text = out.getvalue()
        self.assertIn("demo-task", text)
        self.assertIn("+x = 2", text)
        self.assertIn("HTML report buffered in memory", text)
        self.assertIn("<!doctype html>", summary["buffered_report_html"])
        self.assertEqual(summary["action"], "html_report")

    def test_cli_tui_non_interactive_and_report_html(self) -> None:
        html_path = Path(self._td.name) / "report.html"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(
                [
                    "tui",
                    "--state-dir",
                    str(self.state),
                    "--non-interactive",
                    "--report-html",
                    str(html_path),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("Harness Control Plane", buf.getvalue())
        self.assertTrue(html_path.is_file())
        self.assertIn("demo-task", html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
