"""Real zero-mock E2E tests for pod usage metering and vBilling cost manifests."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from harness import pod
from harness.finops import (
    export_sml_cost_manifest,
    load_pod_usage_record,
    resolve_pod_billing,
)


def _run_supervisor(workdir: str, name: str, script: str, env: dict[str, str]) -> None:
    path = os.path.join(workdir, f"{name}.sh")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(script)
    proc = subprocess.Popen(["/bin/bash", path], cwd=workdir, env=env)
    try:
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


class TestVBillingPodFinopsE2E(unittest.TestCase):
    def test_2xh200_spot_supervisor_to_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            flag = os.path.join(tmp, "busy_flag")
            Path(flag).write_text("busy\n", encoding="utf-8")
            fake_smi = os.path.join(bindir, "nvidia-smi")
            with open(fake_smi, "w", encoding="utf-8") as fh:
                fh.write(
                    "#!/bin/bash\n"
                    "case \"$*\" in\n"
                    "  *--query-gpu=name*)\n"
                    "    printf 'NVIDIA H200 141GB\\nNVIDIA H200 141GB\\n'\n"
                    "    ;;\n"
                    "  *--query-gpu=utilization.gpu*)\n"
                    f"    if [ -f '{flag}' ]; then echo 85; else echo 0; fi\n"
                    "    ;;\n"
                    "  *--query-gpu=memory.free*)\n"
                    "    echo 8192\n"
                    "    ;;\n"
                    "  *)\n"
                    "    echo 0\n"
                    "    ;;\n"
                    "esac\n"
                )
            os.chmod(fake_smi, 0o755)
            env = {
                **os.environ,
                "PATH": bindir + os.pathsep + "/usr/bin" + os.pathsep + "/bin",
                "HARNESS_SUPERVISOR_POLL_SEC": "1",
                "POD_IS_SPOT": "true",
                "POD_DISK_GIB": "500",
                "POD_EGRESS_GIB": "2.5",
                "VBUSY_FLAG": flag,
            }
            worker_cmd = [
                "bash", "-c",
                'sleep 1.3; rm -f "$VBUSY_FLAG"; sleep 1.3',
            ]
            script = pod.build_supervisor_script(
                tmp, worker_cmd,
                profile="gpu-foundry", stagger_vram_mib=0,
                max_retries=0, session="vbilling",
            )
            _run_supervisor(tmp, "vbilling", script, env)

            usage_path = Path(tmp) / "results" / ".pod_usage.json"
            usage = json.loads(usage_path.read_text(encoding="utf-8"))
            self.assertEqual(usage["gpu_sku"], "NVIDIA H200 141GB")
            self.assertEqual(usage["gpu_count"], 2)
            self.assertTrue(usage["is_spot"])
            self.assertGreaterEqual(usage["active_gpu_seconds"], 1)
            self.assertGreaterEqual(usage["idle_gpu_seconds"], 1)
            self.assertEqual(usage["status"], "DONE")

            rate_table_path = Path(tmp) / "rate_table.json"
            rate_table = {
                "as_of": "2026-12-31",
                "gpu_hourly_usd": {
                    "NVIDIA H200": {"on_demand": 3.50, "spot": 1.65},
                    "cpu_only": {"on_demand": 0.12, "spot": 0.04},
                },
                "disk_gib_month_usd": 0.10,
                "egress_gib_usd": 0.05,
            }
            rate_table_path.write_text(json.dumps(rate_table), encoding="utf-8")

            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "requests.json").write_text(
                json.dumps([{"cost": 0.05, "tokens": {"input": 100, "output": 50}}]),
                encoding="utf-8",
            )
            output_path = run_dir / "cost-manifest.json"
            manifest = export_sml_cost_manifest(
                run_dir, output_path=output_path,
                pod_usage=tmp, rate_table=rate_table_path,
            )
            self.assertTrue(output_path.exists())
            self.assertEqual(manifest["hardware_name"], "NVIDIA H200 141GB")
            self.assertEqual(manifest["num_gpus"], 2)
            self.assertEqual(manifest["hourly_rate_usd"], 1.65)
            self.assertEqual(manifest["pod_usage"]["unit_hourly_rate_usd"], 1.65)
            self.assertNotEqual(manifest["hourly_rate_usd"], 3.50)
            self.assertGreater(manifest["compute_idle_waste_usd"], 0)
            self.assertGreater(manifest["storage_cost_usd"], 0)
            self.assertEqual(manifest["egress_cost_usd"], 0.125)
            expected_billed = round(
                manifest["pod_usage"]["compute_billed_cost_usd"]
                + manifest["storage_cost_usd"]
                + manifest["egress_cost_usd"]
                + manifest["api_cost_usd"],
                6,
            )
            self.assertEqual(manifest["billed_cost_usd"], expected_billed)

    def test_cpu_bounty_supervisor_records_cpu_only_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = os.pathsep.join(
                entry for entry in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep)
                if entry and not os.path.exists(os.path.join(entry, "nvidia-smi"))
            )
            env = {
                **os.environ,
                "PATH": clean_path or "/usr/bin:/bin",
                "HARNESS_SUPERVISOR_POLL_SEC": "1",
            }
            script = pod.build_supervisor_script(
                tmp, ["/bin/sleep", "1.2"],
                profile="cpu-bounty", max_retries=0, session="cpu-only",
            )
            _run_supervisor(tmp, "cpu-only", script, env)

            usage_path = Path(tmp) / "results" / ".pod_usage.json"
            usage = json.loads(usage_path.read_text(encoding="utf-8"))
            self.assertEqual(usage["gpu_sku"], "cpu_only")
            self.assertEqual(usage["gpu_count"], 0)
            self.assertEqual(usage["status"], "DONE")

            loaded = load_pod_usage_record(tmp)
            self.assertIsNotNone(loaded)
            rate_table = {
                "as_of": "2026-12-31",
                "gpu_hourly_usd": {
                    "NVIDIA H200": {"on_demand": 3.50, "spot": 1.65},
                    "cpu_only": {"on_demand": 0.12, "spot": 0.04},
                },
                "disk_gib_month_usd": 0.10,
                "egress_gib_usd": 0.05,
            }
            billing = resolve_pod_billing(loaded, rate_table)
            self.assertEqual(billing["gpu_sku"], "cpu_only")
            self.assertEqual(billing["gpu_count"], 0)
            self.assertEqual(billing["units"], 1)
            self.assertEqual(billing["unit_hourly_rate_usd"], 0.12)


if __name__ == "__main__":
    unittest.main()
