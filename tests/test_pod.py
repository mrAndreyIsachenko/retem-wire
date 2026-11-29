"""Unit tests for client-side harness.pod.wait guards (idle GPU stall, log-growth bypass, finish hook, timeout abort)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from harness import cli as harness_cli
from harness import pod


def _probe(status: str | None, gpu_meta: str = "", *, log_bytes: int | None = None) -> SimpleNamespace:
    out = ""
    if status is not None:
        payload: dict[str, object] = {"status": status}
        if log_bytes is not None:
            payload["log_bytes"] = log_bytes
        out = json.dumps(payload)
    out += f"\n__HARNESS_META__\n{gpu_meta}\n__HARNESS_TAIL__\nstep line\n"
    return SimpleNamespace(stdout=out, returncode=0)


class TestPodWaitGuards(unittest.TestCase):
    def test_parse_max_gpu_util(self):
        self.assertEqual(pod._parse_max_gpu_util("98, 120000, 143771; 0, 400, 143771"), 98)
        self.assertEqual(pod._parse_max_gpu_util("0, 400, 143771; 85, 500, 143771"), 85)
        self.assertEqual(pod._parse_max_gpu_util("0, 400, 80000"), 0)
        self.assertIsNone(pod._parse_max_gpu_util(""))
        self.assertIsNone(pod._parse_max_gpu_util("n/a, 0, 0"))
        self.assertIsNone(pod._parse_max_gpu_util("105, 0, 0"))

    def test_sustained_idle_gpu_stall_aborts_syncs_and_runs_finish_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_out = os.path.join(tmp, "hook_env.txt")
            hook = f'env | grep "^HARNESS_POD_" | sort > "{env_out}"'
            ssh_calls: list[str] = []

            probes = [
                _probe("RUNNING", "0, 400, 80000", log_bytes=1024),
                _probe("RUNNING", "2, 400, 80000", log_bytes=1024),
                _probe("RUNNING", "0, 400, 80000", log_bytes=1024),
            ]

            def fake_ssh(host, cmd, **kwargs):
                ssh_calls.append(cmd)
                if len(ssh_calls) <= len(probes):
                    return probes[len(ssh_calls) - 1]
                return SimpleNamespace(stdout="", returncode=0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                    mock.patch.object(pod, "_ssh", side_effect=fake_ssh), \
                    mock.patch.object(pod, "sync_pods", return_value=0) as sync_mock, \
                    mock.patch.object(pod, "report_herdr_task") as herdr_mock, \
                    mock.patch.object(pod.time, "sleep"):
                rc = pod.wait(
                    "u@nebius",
                    "/mnt/nvme/tenet-lab",
                    max_wait_sec=3600,
                    poll_interval_sec=15,
                    local_dir=tmp,
                    max_idle_gpu_sec=30,
                    min_gpu_util=5,
                    session="sml_pod",
                    stop_sync_daemon=True,
                    on_finish_cmd=hook,
                )

            self.assertEqual(rc, 1)
            self.assertIn("GPU idle stall detected", buf.getvalue())
            # 3 status probes + 1 remote session abort SSH call.
            self.assertEqual(len(ssh_calls), 4)
            self.assertIn("tmux kill-session -t sml_pod", ssh_calls[-1])
            self.assertIn('"status": "STALLED"', ssh_calls[-1])
            sync_mock.assert_called_once_with(
                "u@nebius", "/mnt/nvme/tenet-lab", tmp, ("results", "releases"), stop=True,
            )
            self.assertEqual(herdr_mock.call_args.kwargs.get("reason"), "gpu_idle_stall")
            env_text = open(env_out, encoding="utf-8").read()
            self.assertIn("HARNESS_POD_FINAL_STATUS=STALLED", env_text)
            self.assertIn("HARNESS_POD_EXIT_CODE=1", env_text)

    def test_cpu_bound_log_bytes_growth_prevents_false_idle_gpu_stall(self):
        probes = [
            _probe("RUNNING", "0, 400, 80000", log_bytes=1000),
            _probe("RUNNING", "0, 400, 80000", log_bytes=2500),
            _probe("RUNNING", "0, 400, 80000", log_bytes=4200),
            _probe("DONE", "0, 400, 80000", log_bytes=5000),
        ]
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(pod, "_ssh", side_effect=probes), \
                mock.patch.object(pod, "sync_pods", return_value=0) as sync_mock, \
                mock.patch.object(pod.time, "sleep"):
            rc = pod.wait(
                "u@nebius",
                "/work",
                max_wait_sec=3600,
                poll_interval_sec=15,
                local_dir="/local",
                max_idle_gpu_sec=30,
                min_gpu_util=5,
            )
        self.assertEqual(rc, 0)
        sync_mock.assert_called_once_with(
            "u@nebius", "/work", "/local", ("results", "releases"), once=True,
        )

    def test_transient_idle_gpu_resets_when_gpu_active(self):
        probes = [
            _probe("RUNNING", "0, 400, 80000", log_bytes=100),
            _probe("RUNNING", "92, 70000, 80000", log_bytes=100),
            _probe("RUNNING", "0, 400, 80000", log_bytes=100),
            _probe("DONE", "0, 400, 80000", log_bytes=200),
        ]
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(pod, "_ssh", side_effect=probes), \
                mock.patch.object(pod, "sync_pods", return_value=0), \
                mock.patch.object(pod.time, "sleep"):
            rc = pod.wait(
                "u@nebius", "/work", max_wait_sec=3600, poll_interval_sec=15,
                max_idle_gpu_sec=15, min_gpu_util=5,
            )
        self.assertEqual(rc, 0)

    def test_retrying_stays_non_terminal_and_does_not_fire_finish_hook_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "finished.txt")
            hook = f'printf "%s:%s" "$HARNESS_POD_FINAL_STATUS" "$HARNESS_POD_EXIT_CODE" >> "{marker}"'
            probes = [
                _probe("RETRYING", "0, 400, 80000"),
                _probe("RUNNING", "80, 60000, 80000"),
                _probe("DONE", "0, 400, 80000"),
            ]
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(pod, "_ssh", side_effect=probes), \
                    mock.patch.object(pod, "sync_pods", return_value=0) as sync_mock, \
                    mock.patch.object(pod.time, "sleep"):
                rc = pod.wait(
                    "u@nebius", "/work", max_wait_sec=300, local_dir=tmp,
                    stop_sync_daemon=True, on_finish_cmd=hook,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(open(marker, encoding="utf-8").read(), "DONE:0")
            # 1 opportunistic once=True sync on RETRYING + 1 stop=True sync on DONE.
            self.assertEqual(sync_mock.call_count, 2)
            self.assertTrue(sync_mock.call_args_list[0].kwargs.get("once"))
            self.assertTrue(sync_mock.call_args_list[1].kwargs.get("stop"))

    def test_timeout_default_124_vs_abort_on_timeout(self):
        # Default v2 contract: returns EXIT_WAIT_TIMEOUT (124) without killing remote session.
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(pod, "_ssh", return_value=_probe("RUNNING", "50, 1000, 80000")), \
                mock.patch.object(pod, "sync_pods") as sync_mock, \
                mock.patch.object(pod.time, "sleep"), \
                mock.patch.object(pod.time, "monotonic", side_effect=[0.0, 10.0]):
            rc_default = pod.wait("u@nebius", "/work", max_wait_sec=5, local_dir="/local")
        self.assertEqual(rc_default, pod.EXIT_WAIT_TIMEOUT)
        sync_mock.assert_not_called()

        # Explicit abort_on_timeout=True kills remote session, syncs, runs finish hook, returns 1.
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "timeout.txt")
            hook = f'printf "%s:%s" "$HARNESS_POD_FINAL_STATUS" "$HARNESS_POD_EXIT_CODE" > "{marker}"'
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(pod, "_ssh", return_value=_probe("RUNNING", "50, 1000, 80000")) as ssh_mock, \
                    mock.patch.object(pod, "sync_pods", return_value=0) as sync_mock, \
                    mock.patch.object(pod.time, "sleep"), \
                    mock.patch.object(pod.time, "monotonic", side_effect=[0.0, 10.0]):
                rc_abort = pod.wait(
                    "u@nebius", "/work", max_wait_sec=5, local_dir=tmp,
                    session="sml_pod", stop_sync_daemon=True, abort_on_timeout=True,
                    on_finish_cmd=hook,
                )
            self.assertEqual(rc_abort, 1)
            self.assertEqual(ssh_mock.call_count, 2)
            self.assertIn("tmux kill-session -t sml_pod", ssh_mock.call_args.args[1])
            sync_mock.assert_called_once_with(
                "u@nebius", "/work", tmp, ("results", "releases"), stop=True,
            )
            self.assertEqual(open(marker, encoding="utf-8").read(), "TIMEOUT:1")

    def test_cli_pod_wait_dispatches_guard_flags(self):
        with mock.patch.object(pod, "wait", return_value=0) as wait_mock:
            rc = harness_cli.main([
                "pod", "wait",
                "--host", "u@nebius",
                "--workdir", "/mnt/nvme/tenet-lab",
                "--max-wait-sec", "7200",
                "--poll-interval-sec", "20",
                "--local-dir", "/tmp/local",
                "--max-idle-gpu-sec", "1200",
                "--min-gpu-util", "3",
                "--session", "sml_pod",
                "--stop-sync-daemon",
                "--abort-on-timeout",
                "--on-finish-cmd", "bash scripts/remote/nebius_ctl.sh stop",
            ])
        self.assertEqual(rc, 0)
        wait_mock.assert_called_once_with(
            "u@nebius",
            "/mnt/nvme/tenet-lab",
            max_wait_sec=7200,
            poll_interval_sec=20,
            local_dir="/tmp/local",
            max_idle_gpu_sec=1200,
            min_gpu_util=3,
            session="sml_pod",
            stop_sync_daemon=True,
            abort_on_timeout=True,
            on_finish_cmd="bash scripts/remote/nebius_ctl.sh stop",
        )


if __name__ == "__main__":
    unittest.main()
