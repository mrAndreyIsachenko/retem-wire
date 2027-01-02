"""Real zero-mock E2E tests for multi-lease pod supervisors (no mocks/patches)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from harness import pod


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _wait_for(pred, timeout: float = 8.0, interval: float = 0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = pred()
        if value:
            return value
        time.sleep(interval)
    return None


def _start_supervisor(workdir: str, name: str, script: str, env: dict[str, str]):
    path = os.path.join(workdir, f"{name}.sh")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(script)
    return subprocess.Popen(["/bin/bash", path], cwd=workdir, env=env)


class TestPodMultiLeaseE2E(unittest.TestCase):
    def test_concurrent_sessions_keep_independent_leases(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "HARNESS_SUPERVISOR_POLL_SEC": "1"}
            s_fast = pod.build_supervisor_script(
                tmp, ["bash", "-c", "sleep 0.2"],
                profile="cpu-bounty", session="w4b", max_retries=0,
            )
            s_slow = pod.build_supervisor_script(
                tmp, ["bash", "-c", "sleep 1.4"],
                profile="cpu-bounty", session="w8b", max_retries=0,
            )
            p_fast = _start_supervisor(tmp, "fast", s_fast, env)
            p_slow = _start_supervisor(tmp, "slow", s_slow, env)
            try:
                lease_dir = os.path.join(tmp, "results", ".pod_leases")
                fast_lease = os.path.join(lease_dir, "w4b.json")
                slow_lease = os.path.join(lease_dir, "w8b.json")
                done = _wait_for(
                    lambda: (_read_json(fast_lease) or {}).get("status") == "DONE",
                    timeout=5.0,
                )
                self.assertTrue(done, "fast session did not finish")
                slow = _read_json(slow_lease) or {}
                self.assertEqual(slow.get("status"), "RUNNING")
                self.assertIsInstance(slow.get("supervisor_pid"), int)
                os.kill(slow["supervisor_pid"], 0)
                p_fast.wait(timeout=5)
                p_slow.wait(timeout=8)
                self.assertEqual((_read_json(fast_lease) or {}).get("status"), "DONE")
                self.assertEqual((_read_json(slow_lease) or {}).get("status"), "DONE")
            finally:
                for proc in (p_fast, p_slow):
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()

    def test_gpu_stagger_lock_serializes_concurrent_supervisors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            log_path = os.path.join(tmp, "nvidia_calls.log")
            unlock = os.path.join(tmp, "unlock")
            fake_smi = os.path.join(bindir, "nvidia-smi")
            with open(fake_smi, "w", encoding="utf-8") as fh:
                fh.write(
                    "#!/bin/bash\n"
                    f'echo "$(date +%s.%N) ${{TEST_SUPERVISOR_SESSION:-$$}} $*" >> "{log_path}"\n'
                    'if [[ "$*" == *memory.free* ]]; then\n'
                    f'  if [ -f "{unlock}" ]; then echo 8192; else echo 1024; fi\n'
                    "else\n"
                    "  echo 50\n"
                    "fi\n"
                )
            os.chmod(fake_smi, 0o755)
            env = {
                **os.environ,
                "PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
                "HARNESS_STAGGER_POLL_SEC": "1",
                "HARNESS_SUPERVISOR_POLL_SEC": "1",
            }
            sessions = []
            for session in ("s1", "s2"):
                script = pod.build_supervisor_script(
                    tmp, ["bash", "-c", "sleep 0.2"],
                    profile="gpu-foundry", stagger_vram_mib=6144,
                    session=session, max_retries=0,
                )
                sessions.append(_start_supervisor(
                    tmp, session, script, {**env, "TEST_SUPERVISOR_SESSION": session},
                ))
            try:
                time.sleep(1.5)
                with open(log_path, encoding="utf-8") as fh:
                    pre_lines = [ln for ln in fh.read().splitlines() if ln.strip()]
                pre_pids = {ln.split()[1] for ln in pre_lines if "memory.free" in ln}
                self.assertEqual(len(pre_pids), 1,
                                 "second supervisor bypassed stagger lock")
                open(unlock, "w").close()
                for proc in sessions:
                    proc.wait(timeout=10)
                lease_dir = os.path.join(tmp, "results", ".pod_leases")
                for session in ("s1", "s2"):
                    lease = _read_json(os.path.join(lease_dir, f"{session}.json")) or {}
                    self.assertEqual(lease.get("status"), "DONE")
                with open(log_path, encoding="utf-8") as fh:
                    all_pids = {
                        ln.split()[1] for ln in fh.read().splitlines()
                        if ln.strip() and "memory.free" in ln
                    }
                self.assertGreaterEqual(len(all_pids), 2)
            finally:
                for proc in sessions:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()

    def test_cpu_bounty_stall_breaker_distinguishes_busy_from_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_env = {
                **os.environ,
                "HARNESS_SUPERVISOR_POLL_SEC": "1",
                "HARNESS_STAGGER_POLL_SEC": "1",
            }
            spin_code = (
                "import sys, time\n"
                "sys.stdout.write('spinning\\n')\n"
                "sys.stdout.flush()\n"
                "end = time.monotonic() + 3.6\n"
                "x = 0\n"
                "while time.monotonic() < end:\n"
                "    x += 1\n"
            )
            busy = pod.build_supervisor_script(
                tmp, [sys.executable, "-c", spin_code],
                profile="cpu-bounty", max_retries=0,
                stall_timeout_sec=3, session="busy",
            )
            p_busy = _start_supervisor(tmp, "busy", busy, base_env)
            try:
                p_busy.wait(timeout=15)
            finally:
                if p_busy.poll() is None:
                    p_busy.kill()
                    p_busy.wait()
            lease_dir = os.path.join(tmp, "results", ".pod_leases")
            busy_lease = _read_json(os.path.join(lease_dir, "busy.json")) or {}
            self.assertEqual(busy_lease.get("status"), "DONE")
            self.assertNotEqual(busy_lease.get("last_exit_code"), 124)

            idle = pod.build_supervisor_script(
                tmp, ["sleep", "20"],
                profile="cpu-bounty", max_retries=0,
                stall_timeout_sec=3, session="idle",
            )
            p_idle = _start_supervisor(tmp, "idle", idle, base_env)
            try:
                idle_lease_path = os.path.join(lease_dir, "idle.json")
                terminal = _wait_for(
                    lambda: ((_read_json(idle_lease_path) or {}).get("status")
                             in ("ERROR", "DONE", "STALLED")),
                    timeout=12.0,
                )
                self.assertTrue(terminal, "idle worker was not terminated")
                p_idle.wait(timeout=5)
            finally:
                if p_idle.poll() is None:
                    p_idle.kill()
                    p_idle.wait()
            idle_lease = _read_json(os.path.join(lease_dir, "idle.json")) or {}
            self.assertEqual(idle_lease.get("status"), "ERROR")
            self.assertEqual(idle_lease.get("last_exit_code"), 124)
            with open(os.path.join(tmp, "results", "worker.log"),
                      encoding="utf-8") as fh:
                self.assertIn("STALL DETECTED", fh.read())

            silent_busy_code = (
                "import sys, time\n"
                "sys.stdout.write('booted\\n')\n"
                "sys.stdout.flush()\n"
                "end = time.monotonic() + 20.0\n"
                "x = 0\n"
                "while time.monotonic() < end:\n"
                "    x += 1\n"
            )
            silent_busy = pod.build_supervisor_script(
                tmp, [sys.executable, "-c", silent_busy_code],
                profile="cpu-bounty", max_retries=2,
                stall_timeout_sec=120, max_log_silence_sec=3,
                session="silent_busy",
            )
            p_sbusy = _start_supervisor(tmp, "silent_busy", silent_busy, base_env)
            try:
                sb_lease_path = os.path.join(lease_dir, "silent_busy.json")
                terminal = _wait_for(
                    lambda: ((_read_json(sb_lease_path) or {}).get("status")
                             in ("ERROR", "DONE", "STALLED")),
                    timeout=12.0,
                )
                self.assertTrue(terminal, "active-util silent worker was not terminated")
                p_sbusy.wait(timeout=5)
            finally:
                if p_sbusy.poll() is None:
                    p_sbusy.kill()
                    p_sbusy.wait()
            sb_lease = _read_json(os.path.join(lease_dir, "silent_busy.json")) or {}
            self.assertEqual(sb_lease.get("status"), "ERROR")
            self.assertEqual(sb_lease.get("last_exit_code"), 78)
            self.assertEqual(sb_lease.get("attempt"), 1)
            with open(os.path.join(tmp, "results", "worker.log"),
                      encoding="utf-8") as fh:
                self.assertIn("HARD LOG SILENCE DETECTED", fh.read())


if __name__ == "__main__":
    unittest.main()
