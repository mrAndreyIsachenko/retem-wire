"""Cloud GPU pod orchestration over SSH (stdlib only).

Subcommands wired through ``harness.cli pod``:
- ``preflight``: zero-side-effect GPU/VRAM/.env check on a remote pod.
- ``sync``: rsync results/releases from the pod to local storage (daemonizable).
- ``launch``: start a supervised worker run in tmux on the pod.
- ``wait``: blocking zero-token status monitor for a launched run.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time

from .herdr import report_herdr_task

__all__ = [
    "SSH_OPTS", "EXIT_WAIT_TIMEOUT", "EXIT_HOST_STOPPED",
    "DETERMINISTIC_EXIT_CODES", "preflight", "sync_pods", "launch", "wait",
    "logs", "_parse_max_gpu_util", "_abort_remote_session", "_run_finish_hook",
]

# Exit-code contract for ``pod wait`` (Nebius Pod Lifecycle v2):
# 0 = DONE, 1 = ERROR/LEASE_GRACE/STALLED, 124 = wait timeout (VM kept alive),
# 125 = host stopped/unreachable (candidate for Spot-preemption recovery).
EXIT_WAIT_TIMEOUT = 124
EXIT_HOST_STOPPED = 125
# Worker exit codes that must never be retried (argparse usage / EX_CONFIG).
DETERMINISTIC_EXIT_CODES = (2, 78)
USAGE_FILE = "results/.pod_usage.json"

POD_PROFILES: dict[str, dict[str, object]] = {
    'gpu-foundry': {
        'forbid_gpu': False,
        'require_gpu': True,
        'require_hf_token': True,
        'default_stagger_vram_mib': 6144,
    },
    'cpu-bounty': {
        'forbid_gpu': True,
        'require_gpu': False,
        'require_hf_token': False,
        'default_stagger_vram_mib': 0,
    },
}


def resolve_pod_profile(profile: str = 'gpu-foundry') -> dict[str, object]:
    """Return the pod profile configuration or raise ``ValueError``."""
    if profile not in POD_PROFILES:
        raise ValueError(f'unknown pod profile: {profile!r}')
    return POD_PROFILES[profile]


def check_forbid_gpu(host: str) -> tuple[bool, str]:
    """Verify a CPU-only pod has no GPUs (unless overridden by env)."""
    res = _ssh(host, 'nvidia-smi -L 2>/dev/null || true', check=False, timeout=20)
    out = (res.stdout or '').strip()
    if 'GPU ' in out and os.environ.get('BOUNTY_ALLOW_GPU_HUNT') != '1':
        return (False, out)
    return (True, out)


def _parse_max_gpu_util(gpu_meta: str) -> int | None:
    """Return max GPU utilization (%) across ``nvidia-smi`` rows, or ``None``."""
    values: list[int] = []
    for row in (gpu_meta or "").split(";"):
        row = row.strip()
        if not row:
            continue
        first = row.split(",")[0].strip()
        try:
            value = int(first)
        except ValueError:
            continue
        if 0 <= value <= 100:
            values.append(value)
    return max(values) if values else None


def _sanitize_session_name(session: str | None) -> str:
    """Return a filesystem-safe session name (``default`` when empty)."""
    if not session:
        return "default"
    return "".join(c if (c.isalnum() or c in "_.-") else "_" for c in session)


def _abort_remote_session(host: str, workdir: str, *, session: str | None = None,
                          status_label: str = "STALLED") -> None:
    """Best-effort remote cleanup: kill tmux session (if named) and mark status."""
    wdir_q = shlex.quote(workdir)
    status_q = shlex.quote(STATUS_FILE)
    parts = [f"cd {wdir_q} 2>/dev/null || true"]
    if session:
        parts.append(f"tmux kill-session -t {shlex.quote(session)} 2>/dev/null || true")
    parts.append(
        f'printf \'{{"status": "{status_label}", "updated_at": "%s"}}\\n\' '
        f'"$(date -u +%FT%TZ)" > {status_q}.tmp && mv -f {status_q}.tmp {status_q}'
    )
    if session:
        lease_q = shlex.quote(f"{LEASES_DIR}/{_sanitize_session_name(session)}.json")
        parts.append(f"mkdir -p {shlex.quote(LEASES_DIR)}")
        parts.append(
            f'printf \'{{"status": "{status_label}", "session": "{_sanitize_session_name(session)}", '
            f'"updated_at": "%s"}}\\n\' "$(date -u +%FT%TZ)" > {lease_q}.tmp && mv -f {lease_q}.tmp {lease_q}'
        )
    try:
        _ssh(host, " && ".join(parts), check=False, timeout=15)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError):
        pass


def _run_finish_hook(cmd: str | None, *, host: str, workdir: str,
                     final_status: str, exit_code: int) -> int:
    """Execute ``cmd`` locally on terminal exit with ``HARNESS_POD_*`` env vars."""
    if not cmd or final_status in ("RETRYING", "CHECKPOINT"):
        return 0
    env = {
        **os.environ,
        "HARNESS_POD_HOST": host,
        "HARNESS_POD_WORKDIR": workdir,
        "HARNESS_POD_FINAL_STATUS": final_status,
        "HARNESS_POD_EXIT_CODE": str(exit_code),
    }
    try:
        proc = subprocess.run(["/bin/sh", "-c", cmd], env=env, check=False, timeout=300)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"pod wait: finish hook failed: {exc}", flush=True)
        return 1
    print(f"pod wait: finish hook exited with rc={proc.returncode} "
          f"(final_status={final_status})", flush=True)
    return proc.returncode

SSH_OPTS = (
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "BatchMode=yes",
)

PID_FILE = ".harness/pod_sync.pid"
LOG_FILE = ".harness/pod_sync.log"
STATUS_FILE = "results/.pod_status.json"
LEASES_DIR = "results/.pod_leases"
STAGGER_LOCK_FILE = "results/.pod_stagger.lock"

# Markers a live vLLM engine logs once its KV cache has been sized. A staggered
# launch waits for either marker (or enough free VRAM) before starting a worker.
ENGINE_MARKERS = ("VLLM::EngineCore", "Available KV cache memory")
GPU_QUERY = (
    "nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu "
    "--format=csv,noheader,nounits"
)


def _ssh(host: str, command: str, *, check: bool = True,
         timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", *SSH_OPTS, host, command],
        capture_output=True, text=True, check=check, timeout=timeout,
    )


def preflight(host: str, workdir: str, min_free_vram_mib: int = 6144,
              min_free_ram_mib: int = 8192, *,
              profile: str = 'gpu-foundry') -> int:
    """Check GPUs, free disk and HF_TOKEN on ``host``; return 0 iff all pass."""
    cfg = resolve_pod_profile(profile)
    if cfg['forbid_gpu']:
        cpu_ok, gpu_out = check_forbid_gpu(host)
        if not cpu_ok:
            print(f"preflight: forbid_gpu=true violated on profile={profile!r}: {gpu_out}")
            return DETERMINISTIC_EXIT_CODES[0]
        print("cpu-only: verified (0 GPUs, forbid_gpu=true)")
        ok = True
        try:
            disk = _ssh(host, "df -BG --output=size,used,avail " + workdir).stdout.strip().splitlines()
            if len(disk) >= 2:
                cols = disk[-1].split()
                print(f"disk[{workdir}]: total={cols[0]} used={cols[1]} avail={cols[2]}")
            else:
                ok = False
                print(f"disk[{workdir}]: df output unavailable")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError) as exc:
            ok = False
            print(f"disk[{workdir}]: df failed: {exc}")
        try:
            mem_kib = _ssh(
                host, "awk '/^MemAvailable:/ {print $2}' /proc/meminfo",
            ).stdout.strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            mem_kib = ""
        if mem_kib:
            try:
                free_ram_mib = int(mem_kib) // 1024
                ram_good = free_ram_mib >= min_free_ram_mib
                ok = ok and ram_good
                print(f"ram: MemAvailable={free_ram_mib}MiB "
                      f"{'OK' if ram_good else 'BELOW_MIN(' + str(min_free_ram_mib) + ')'}")
            except ValueError:
                print("ram: MemAvailable unavailable (malformed /proc/meminfo)")
        env_probe = "test -f {d}/.env && echo present || echo missing".format(d=workdir)
        try:
            has_env = _ssh(host, env_probe).stdout.strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            has_env = "missing"
        print(f"env: .env {'present' if has_env == 'present' else 'missing'} in {workdir}")
        print(f"preflight: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    ok = True
    try:
        gpu = _ssh(host, GPU_QUERY).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"preflight: nvidia-smi failed: {exc}")
        return 1
    if not gpu:
        print("preflight: no GPUs reported by nvidia-smi")
        ok = False

    for line in gpu.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            ok = False
            continue
        idx, name, total, free = parts[0], parts[1], parts[2], parts[3]
        try:
            free_mib = int(free)
        except ValueError:
            ok = False
            free_mib = -1
        good = free_mib >= min_free_vram_mib
        ok = ok and good
        print(f"gpu[{idx}] {name}: free={free_mib}MiB/{total}MiB "
              f"{'OK' if good else 'BELOW_MIN(' + str(min_free_vram_mib) + ')'}")

    try:
        disk = _ssh(host, "df -BG --output=size,used,avail " + workdir).stdout.strip().splitlines()
        if len(disk) >= 2:
            cols = disk[-1].split()
            print(f"disk[{workdir}]: total={cols[0]} used={cols[1]} avail={cols[2]}")
        else:
            ok = False
            print(f"disk[{workdir}]: df output unavailable")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError) as exc:
        ok = False
        print(f"disk[{workdir}]: df failed: {exc}")

    # System RAM headroom (MemAvailable from /proc/meminfo, in MiB).
    try:
        mem_kib = _ssh(
            host, "awk '/^MemAvailable:/ {print $2}' /proc/meminfo",
        ).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        mem_kib = ""
    if mem_kib:
        try:
            free_ram_mib = int(mem_kib) // 1024
            ram_good = free_ram_mib >= min_free_ram_mib
            ok = ok and ram_good
            print(f"ram: MemAvailable={free_ram_mib}MiB "
                  f"{'OK' if ram_good else 'BELOW_MIN(' + str(min_free_ram_mib) + ')'}")
        except ValueError:
            print("ram: MemAvailable unavailable (malformed /proc/meminfo)")

    env_probe = (
        "test -f {d}/.env && grep -q '^HF_TOKEN=' {d}/.env && echo present || echo missing"
    ).format(d=workdir)
    try:
        hf = _ssh(host, env_probe).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        hf = "missing"
    hf_ok = hf == "present"
    ok = ok and hf_ok
    print(f"env: HF_TOKEN {'present' if hf_ok else 'MISSING'} in {workdir}/.env")
    print("env note: use UV_NO_SYNC=1 SKIP_UV_SYNC=1 for remote workers")
    print(f"preflight: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, ValueError, TypeError):
        return False
    return True


def _rsync_once(host: str, remote_dir: str, local_dir: str,
                paths: tuple[str, ...]) -> int:
    os.makedirs(local_dir, exist_ok=True)
    rc = 0
    for rel in paths:
        result = subprocess.run(
            ["rsync", "-az", "--partial",
             "--exclude", "external_evals/*/raw/*/samples_*.jsonl",
             f"{host}:{remote_dir.rstrip('/')}/{rel}/", os.path.join(local_dir, rel) + "/"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            err = result.stderr.strip()
            if result.returncode == 23 and "No such file or directory" in err:
                continue
            rc = result.returncode
            print(f"pod sync: rsync {rel} failed: {err}")
        else:
            print(f"pod sync: {rel} synced")
    return rc


def _write_pid_file(path: str, pid: int) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(str(pid))
    os.replace(tmp, path)


def _read_pid(path: str) -> int | None:
    if not os.path.exists(path):
        return None
    try:
        pid = int(open(path, encoding="utf-8").read().strip())
    except (ValueError, OSError):
        return None
    return pid if _pid_alive(pid) else None


def sync_pods(host: str, remote_dir: str, local_dir: str,
              paths: tuple[str, ...] = ("results", "releases"), *,
              daemon: bool = False, stop: bool = False, once: bool = False,
              interval: int = 60, _daemon_loop: bool = False) -> int:
    """Manage rsync pulls from the pod; supports daemon lifecycle."""
    pid_path = os.path.join(local_dir, PID_FILE)
    os.makedirs(os.path.dirname(pid_path), exist_ok=True)

    if _daemon_loop:  # pragma: no cover - exercised indirectly via subprocess
        with open(os.path.join(local_dir, LOG_FILE), "a", encoding="utf-8") as log:
            _write_pid_file(pid_path, os.getpid())
            while True:
                rc = _rsync_once(host, remote_dir, local_dir, paths)
                log.write(f"cycle rc={rc} t={int(time.time())}\n")
                log.flush()
                time.sleep(max(1, interval))

    pid = _read_pid(pid_path)

    if stop:
        if pid is not None:
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"pod sync: sent SIGTERM to daemon pid {pid}")
            except OSError as exc:
                print(f"pod sync: failed to stop pid {pid}: {exc}")
        else:
            print("pod sync: no live daemon to stop")
        if os.path.exists(pid_path):
            os.remove(pid_path)
        rc = _rsync_once(host, remote_dir, local_dir, paths)
        print("pod sync: final pass complete")
        return rc

    if daemon:
        if pid is not None:
            print(f"pod sync: daemon already running (pid {pid})")
            return 0
        os.makedirs(local_dir, exist_ok=True)
        log_handle = open(os.path.join(local_dir, LOG_FILE), "a", encoding="utf-8")
        try:
            child = subprocess.Popen(
                [sys.executable, "-m", "harness.cli", "pod", "sync",
                 "--host", host, "--remote-dir", remote_dir, "--local-dir", local_dir,
                 "--paths", ",".join(paths), "--interval", str(interval),
                 "--_daemon-loop"],
                stdout=log_handle, stderr=log_handle,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                cwd=local_dir,
            )
        finally:
            log_handle.close()
        _write_pid_file(pid_path, child.pid)
        print(f"pod sync: daemon started (pid {child.pid})")
        return 0

    # --once and the bare default both do a single pass.
    return _rsync_once(host, remote_dir, local_dir, paths)


def _free_vram_mib(host: str) -> int | None:
    """Largest free VRAM across GPUs, or ``None`` when nvidia-smi is unavailable."""
    try:
        out = _ssh(
            host,
            "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits",
            check=False,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None
    values = []
    for line in out.splitlines():
        try:
            values.append(int(line.strip()))
        except ValueError:
            continue
    return max(values) if values else None


def build_supervisor_script(workdir: str, worker_cmd: list[str], *,
                            stagger_vram_mib: int = 6144,
                            on_checkpoint: str | None = None,
                            max_retries: int = 2,
                            stall_timeout_sec: int = 1200,
                            max_log_silence_sec: int = 900,
                            grace_on_error_sec: int = 0,
                            profile: str = 'gpu-foundry',
                            session: str = "default") -> str:
    """Render the remote bash supervisor used by :func:`launch`.

    The supervisor owns ``results/.pod_status.json`` (atomic ``tmp`` + ``mv``
    writes), runs the worker in its own ``setsid`` process group so retries
    and stall kills take the whole tree down, and implements the v2 lease
    lifecycle: ``RUNNING`` -> ``RETRYING`` (non-terminal) / ``DONE`` /
    ``ERROR`` / ``LEASE_GRACE``.
    """
    cfg = resolve_pod_profile(profile)
    forbid_gpu = bool(cfg['forbid_gpu'])
    worker = " ".join(shlex.quote(part) for part in worker_cmd)
    marker_re = "|".join(ENGINE_MARKERS)
    checkpoint_hook = on_checkpoint or "true"
    max_attempts = max_retries + 1
    safe_session = _sanitize_session_name(session)
    cpu_util_assign = (
        'MAXUTIL=$(ps -Ao pid=,pgid=,%cpu= 2>/dev/null | '
        'awk -v g="$WORKER_PID" \'$1 == g || $2 == g {s += $3} END {printf "%d", s+0}\' )'
    )
    if forbid_gpu:
        stagger_block = ""
        maxutil_block = cpu_util_assign
    else:
        markers_repr = repr(tuple(ENGINE_MARKERS))
        stagger_block = "" if stagger_vram_mib <= 0 else f'''STAGGER_POLL_SEC="${{HARNESS_STAGGER_POLL_SEC:-10}}"
python3 - {stagger_vram_mib} "$STAGGER_POLL_SEC" {STAGGER_LOCK_FILE} results/vllm.log <<'PYSTAGGER'
import fcntl, os, sys, time
need = int(sys.argv[1]); poll = float(sys.argv[2])
lock_path, vllm_log = sys.argv[3], sys.argv[4]
markers = {markers_repr}
fd = open(lock_path, "w")
fcntl.flock(fd, fcntl.LOCK_EX)
try:
    seen_marker = False
    for _ in range(60):
        out = os.popen("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null").read()
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        if not vals or max(vals) >= need:
            break
        try:
            data = open(vllm_log, errors="ignore").read()
        except OSError:
            data = ""
        if any(m in data for m in markers):
            seen_marker = True
            break
        time.sleep(poll)
    if seen_marker:
        time.sleep(1)
finally:
    fcntl.flock(fd, fcntl.LOCK_UN)
    fd.close()
PYSTAGGER
'''
        maxutil_block = (
            'if command -v nvidia-smi >/dev/null 2>&1; then\n'
            '        MAXUTIL=$(nvidia-smi --query-gpu=utilization.gpu '
            '--format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)\n'
            '        case "$MAXUTIL" in \'\'|*[!0-9]*) MAXUTIL="" ;; esac\n'
            '      else MAXUTIL=""; fi\n'
            '      if [ -z "$MAXUTIL" ]; then\n'
            f'        {cpu_util_assign}\n'
            '      fi'
        )
    return f"""cd {shlex.quote(workdir)} || exit 1
export PYTHONUNBUFFERED=1 UV_NO_SYNC=1 SKIP_UV_SYNC=1
mkdir -p results results/logs {LEASES_DIR}
USAGE_FILE_PATH="{USAGE_FILE}"
GPU_SKU="cpu_only"
GPU_COUNT=0
if [ "{'true' if forbid_gpu else 'false'}" = "false" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINES=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d')
  if [ -n "$GPU_LINES" ]; then
    GPU_COUNT=$(printf '%s\\n' "$GPU_LINES" | wc -l | tr -d '[:space:]')
    GPU_SKU=$(printf '%s\\n' "$GPU_LINES" | head -1 | sed 's/^[[:space:]]*//; s/[[:space:]]*$//; s/"//g; s/\\\\//g')
  fi
fi
case "${{POD_IS_SPOT:-}}" in 1|true|TRUE|yes|YES) IS_SPOT=true ;; *) IS_SPOT=false ;; esac
DISK_GIB=0
if [ -n "${{POD_DISK_GIB:-}}" ]; then
  DISK_GIB="$POD_DISK_GIB"
else
  DISK_USED_KB=$(df -Pk . 2>/dev/null | awk 'NR==2 {{print $3}}')
  case "$DISK_USED_KB" in ''|*[!0-9]*) DISK_USED_KB=0 ;; esac
  DISK_GIB=$(awk -v kb="$DISK_USED_KB" 'BEGIN {{printf "%.6f", kb / 1048576.0}}')
fi
EGRESS_GIB="${{POD_EGRESS_GIB:-0}}"
STARTED_EPOCH=$(date +%s)
ACTIVE_SECONDS=0
IDLE_SECONDS=0
PEAK_UTIL=0
LAST_TICK_EPOCH=$STARTED_EPOCH
SUPERVISOR_POLL_SEC="${{HARNESS_SUPERVISOR_POLL_SEC:-15}}"
if [ -s results/worker.log ]; then
  cp -f results/worker.log "results/logs/worker_$(date -u +%Y%m%dT%H%M%SZ).log" 2>/dev/null || true
fi
: > results/worker.log
rm -f results/.pod_stop_reason.json
STARTED_AT=$(date -u +%FT%TZ)
SUPERVISOR_PID=$$
MAX_ATTEMPTS={max_attempts}
ATTEMPT=1
WORKER_PID=""
WORKER_PGID=""
LAST_EXIT_CODE=null
GRACE_UNTIL=null
LAST_PROGRESS_EPOCH=$(date +%s)
LAST_PROGRESS_AT="$STARTED_AT"
LAST_BYTES=0
file_size() {{
  stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || wc -c < "$1" 2>/dev/null || echo 0
}}
log_size() {{
  local live s2
  live=$(ls -t results/external_evals/*/raw/*/lm_eval_live.log results/external_evals/*/raw/*/*/lm_eval_live.log 2>/dev/null | head -1)
  s2=0
  if [ -n "$live" ]; then s2=$(file_size "$live"); fi
  echo $(( $(file_size results/worker.log) + s2 ))
}}
emit() {{
  local now payload
  now=$(date -u +%FT%TZ)
  payload=$(printf '{{"status": "%s", "session": "{safe_session}", "profile": "{profile}", "attempt": %s, "max_attempts": %s, "supervisor_pid": %s, "worker_pgid": %s, "started_at": "%s", "updated_at": "%s", "log_bytes": %s, "last_progress_at": "%s", "last_exit_code": %s, "grace_until": %s}}' \\
    "$1" "${{ATTEMPT:-1}}" "$MAX_ATTEMPTS" "$SUPERVISOR_PID" \\
    "${{WORKER_PGID:-null}}" "$STARTED_AT" "$now" "$(log_size)" \\
    "${{LAST_PROGRESS_AT:-$now}}" "${{LAST_EXIT_CODE:-null}}" \\
    "${{GRACE_UNTIL:-null}}")
  printf '%s\\n' "$payload" > {STATUS_FILE}.tmp.$$ 2>/dev/null && mv -f {STATUS_FILE}.tmp.$$ {STATUS_FILE}
  printf '%s\\n' "$payload" > {LEASES_DIR}/{safe_session}.json.tmp.$$ 2>/dev/null && mv -f {LEASES_DIR}/{safe_session}.json.tmp.$$ {LEASES_DIR}/{safe_session}.json
  emit_usage "$1"
}}
emit_usage() {{
  local now_s wall_sec disk_gib_hours usage_payload
  now_s=$(date +%s)
  wall_sec=$((now_s - STARTED_EPOCH))
  if [ "$wall_sec" -lt 0 ]; then wall_sec=0; fi
  disk_gib_hours=$(awk -v d="$DISK_GIB" -v w="$wall_sec" 'BEGIN {{printf "%.6f", d * (w / 3600.0)}}')
  usage_payload=$(printf '{{"schema": "retem.pod_usage.v1", "session": "{safe_session}", "profile": "{profile}", "status": "%s", "gpu_sku": "%s", "gpu_count": %s, "is_spot": %s, "wall_seconds": %s, "active_gpu_seconds": %s, "idle_gpu_seconds": %s, "peak_util_pct": %s, "disk_gib": %s, "disk_gib_hours": %s, "egress_gib": %s, "started_at": "%s", "updated_at": "%s"}}' \\
    "$1" "$GPU_SKU" "$GPU_COUNT" "$IS_SPOT" "$wall_sec" "$ACTIVE_SECONDS" "$IDLE_SECONDS" "$PEAK_UTIL" "$DISK_GIB" "$disk_gib_hours" "$EGRESS_GIB" "$STARTED_AT" "$(date -u +%FT%TZ)")
  printf '%s\\n' "$usage_payload" > "$USAGE_FILE_PATH.tmp.$$" 2>/dev/null && mv -f "$USAGE_FILE_PATH.tmp.$$" "$USAGE_FILE_PATH"
  printf '%s\\n' "$usage_payload" > {LEASES_DIR}/{safe_session}.usage.json.tmp.$$ 2>/dev/null && mv -f {LEASES_DIR}/{safe_session}.usage.json.tmp.$$ {LEASES_DIR}/{safe_session}.usage.json
}}
terminal_error() {{
  if [ "{grace_on_error_sec}" -gt 0 ] 2>/dev/null; then
    local gts
    gts=$(date -u -d "+{grace_on_error_sec} seconds" +%FT%TZ 2>/dev/null || date -u +%FT%TZ)
    GRACE_UNTIL="\\"$gts\\""
    emit LEASE_GRACE
    sleep {grace_on_error_sec}
    GRACE_UNTIL=null
  fi
  emit ERROR
}}
# Staggered start: wait until a peer engine has sized its KV cache or free VRAM
# is high enough for this worker.
{stagger_block}retries=0
while true; do
  ATTEMPT=$((retries + 1))
  LAST_PROGRESS_EPOCH=$(date +%s)
  LAST_PROGRESS_AT=$(date -u +%FT%TZ)
  LAST_BYTES=0
  emit RUNNING
  printf '\\n[supervisor] === attempt %d/%d START %s ===\\n' "$ATTEMPT" "$MAX_ATTEMPTS" "$(date -u +%FT%TZ)" >> results/worker.log
  if command -v setsid >/dev/null 2>&1; then
    setsid {worker} >> results/worker.log 2>&1 &
  else
    python3 -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' {worker} >> results/worker.log 2>&1 &
  fi
  WORKER_PID=$!
  WORKER_PGID=$WORKER_PID
  STALL_KILLED=0
  HARD_SILENCE_KILLED=0
  # stall breaker: kill the whole worker process group when the log stops
  # growing while every GPU is idle, then treat the attempt as rc=124.
  while kill -0 "$WORKER_PID" 2>/dev/null; do
    sleep "$SUPERVISOR_POLL_SEC"
    kill -0 "$WORKER_PID" 2>/dev/null || break
    NEW_BYTES=$(log_size)
    if [ "$NEW_BYTES" -gt "$LAST_BYTES" ]; then
      LAST_BYTES=$NEW_BYTES
      LAST_PROGRESS_EPOCH=$(date +%s)
      LAST_PROGRESS_AT=$(date -u +%FT%TZ)
    fi
    {maxutil_block}
    kill -0 "$WORKER_PID" 2>/dev/null || break
    case "$(ps -o stat= -p "$WORKER_PID" 2>/dev/null | tr -d '[:space:]')" in Z*) break ;; esac
    NOW_TICK=$(date +%s)
    DELTA=$((NOW_TICK - LAST_TICK_EPOCH))
    if [ "$DELTA" -lt 0 ]; then DELTA=0; fi
    LAST_TICK_EPOCH=$NOW_TICK
    if [ -n "$MAXUTIL" ] && [ "$MAXUTIL" -ge 5 ]; then
      ACTIVE_SECONDS=$((ACTIVE_SECONDS + DELTA))
    else
      IDLE_SECONDS=$((IDLE_SECONDS + DELTA))
    fi
    if [ -n "$MAXUTIL" ] && [ "$MAXUTIL" -gt "$PEAK_UTIL" ]; then
      PEAK_UTIL=$MAXUTIL
    fi
    if [ "{max_log_silence_sec}" -gt 0 ] 2>/dev/null; then
      AGE=$(( $(date +%s) - LAST_PROGRESS_EPOCH ))
      if [ "$AGE" -ge {max_log_silence_sec} ]; then
        {{
          printf '\\n[supervisor] HARD LOG SILENCE DETECTED at %s (no log progress for %ds >= %ds, util=%s%%)\\n' "$(date -u +%FT%TZ)" "$AGE" "{max_log_silence_sec}" "$MAXUTIL"
          ps -eo pid,pgid,stat,rss,pcpu,args
        }} >> results/worker.log 2>&1
        kill -TERM -"$WORKER_PID" 2>/dev/null
        sleep 2
        kill -KILL -"$WORKER_PID" 2>/dev/null
        HARD_SILENCE_KILLED=1
        break
      fi
    fi
    if [ "{stall_timeout_sec}" -gt 0 ] 2>/dev/null; then
      AGE=$(( $(date +%s) - LAST_PROGRESS_EPOCH ))
      if [ "$AGE" -ge {stall_timeout_sec} ] && [ "$MAXUTIL" -lt 2 ]; then
        {{
          printf '\\n[supervisor] STALL DETECTED at %s (no log progress for %ds, gpu_util=%s%%)\\n' "$(date -u +%FT%TZ)" "$AGE" "$MAXUTIL"
          ps -eo pid,pgid,stat,rss,pcpu,args
          cat /proc/pressure/memory 2>/dev/null
          cat /proc/pressure/io 2>/dev/null
        }} >> results/worker.log 2>&1
        kill -TERM -"$WORKER_PID" 2>/dev/null
        sleep 2
        kill -KILL -"$WORKER_PID" 2>/dev/null
        STALL_KILLED=1
        break
      fi
    fi
    emit RUNNING
  done
  if [ "$HARD_SILENCE_KILLED" -eq 1 ]; then
    RC={DETERMINISTIC_EXIT_CODES[1]}
  elif [ "$STALL_KILLED" -eq 1 ]; then
    RC=124
  else
    wait "$WORKER_PID" 2>/dev/null
    RC=$?
  fi
  WORKER_PID=""
  WORKER_PGID=""
  LAST_EXIT_CODE=$RC
  printf '\\n[supervisor] === attempt %d exit_code=%d %s ===\\n' "$ATTEMPT" "$RC" "$(date -u +%FT%TZ)" >> results/worker.log
  if [ "$RC" -eq 0 ]; then
    emit DONE
    break
  fi
  case "$RC" in
    {DETERMINISTIC_EXIT_CODES[0]}|{DETERMINISTIC_EXIT_CODES[1]}) terminal_error; break ;;
  esac
  retries=$((retries + 1))
  if [ "$retries" -gt {max_retries} ]; then
    terminal_error
    break
  fi
  emit RETRYING
  {checkpoint_hook}
  sleep 5
done
"""


def launch(host: str, workdir: str, session: str, worker_cmd: list[str], *,
           stagger_vram_mib: int = 6144, on_checkpoint: str | None = None,
           max_retries: int = 2, stall_timeout_sec: int = 1200,
           max_log_silence_sec: int = 900,
           grace_on_error_sec: int = 0,
           profile: str = 'gpu-foundry') -> int:
    """Launch a supervised worker in tmux on the pod with VRAM stagger gating."""
    cfg = resolve_pod_profile(profile)
    if not worker_cmd:
        print("pod launch: empty worker command")
        return 1

    effective_stagger = stagger_vram_mib
    if cfg['forbid_gpu']:
        cpu_ok, gpu_out = check_forbid_gpu(host)
        if not cpu_ok:
            print(f"pod launch: forbid_gpu=true violated on profile={profile!r}: {gpu_out}")
            return DETERMINISTIC_EXIT_CODES[0]
        effective_stagger = 0
    else:
        free = _free_vram_mib(host)
        if free is not None and free < stagger_vram_mib:
            print(f"pod launch: free VRAM {free}MiB < {stagger_vram_mib}MiB; "
                  f"supervisor will stagger until ready")

    script = build_supervisor_script(
        workdir, worker_cmd,
        stagger_vram_mib=effective_stagger,
        on_checkpoint=on_checkpoint,
        max_retries=max_retries,
        stall_timeout_sec=stall_timeout_sec,
        max_log_silence_sec=max_log_silence_sec,
        grace_on_error_sec=grace_on_error_sec,
        profile=profile,
        session=session,
    )
    quoted_session = shlex.quote(session)
    launch_cmd = (
        f"tmux kill-session -t {quoted_session} 2>/dev/null || true; "
        f"tmux new-session -d -s {quoted_session} {shlex.quote(script)}"
    )
    try:
        _ssh(host, launch_cmd, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"pod launch: tmux session failed: {exc}")
        return 1
    print(f"pod launch: session {session!r} started on {host} in {workdir} "
          f"(stagger {effective_stagger}MiB, retries {max_retries})", flush=True)
    if on_checkpoint:
        print(f"pod launch: on-checkpoint hook: {on_checkpoint}", flush=True)
    return 0


def logs(host: str, workdir: str, *, lines: int = 60, follow: bool = False) -> int:
    """Show or follow live worker + lm-eval logs and GPU telemetry on the pod."""
    wdir = shlex.quote(workdir)
    header_cmd = (
        f"cd {wdir} 2>/dev/null || true; "
        f"echo '=== POD STATUS ==='; cat {STATUS_FILE} 2>/dev/null || echo '(no status file)'; "
        f"echo '=== GPU & VRAM ==='; "
        f"nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu "
        f"--format=csv,noheader 2>/dev/null || echo '(nvidia-smi unavailable)'; "
        f"echo '=== DISK ==='; df -h {wdir} 2>/dev/null | tail -n 2 || true; "
        f"echo '=== WORKER LOG (last {int(lines)} lines) ==='; "
        f"tail -n {int(lines)} results/worker.log 2>/dev/null || echo '(no results/worker.log yet)'; "
        f"LIVE_EVAL=$(ls -t results/external_evals/*/raw/*/lm_eval_live.log "
        f"results/external_evals/*/raw/*/*/lm_eval_live.log 2>/dev/null | head -1); "
        f"if [ -n \"$LIVE_EVAL\" ]; then "
        f"echo \"=== ACTIVE LM_EVAL ($LIVE_EVAL) ===\"; tail -n 15 \"$LIVE_EVAL\" 2>/dev/null; fi"
    )
    if not follow:
        proc = subprocess.run(["ssh", *SSH_OPTS, host, header_cmd])
        return proc.returncode
    follow_cmd = (
        header_cmd
        + "; echo '=== FOLLOWING LIVE STREAM (Ctrl+C to detach) ==='; "
        + "tail -n 0 -F results/worker.log "
        + "$(ls -t results/external_evals/*/raw/*/lm_eval_live.log "
        + "results/external_evals/*/raw/*/*/lm_eval_live.log 2>/dev/null | head -2) 2>/dev/null"
    )
    proc = subprocess.run(["ssh", *SSH_OPTS, host, follow_cmd])
    return proc.returncode


def wait(host: str, workdir: str, *, max_wait_sec: int = 180,
         poll_interval_sec: int = 15, local_dir: str | None = None,
         paths: tuple[str, ...] = ("results", "releases"),
         max_unreachable_polls: int = 4, max_idle_gpu_sec: int = 0,
         min_gpu_util: int = 5, session: str | None = None,
         stop_sync_daemon: bool = False, abort_on_timeout: bool = False,
         on_finish_cmd: str | None = None,
         profile: str = 'gpu-foundry') -> int:
    """Blocking status monitor for a launched run (Nebius lifecycle v2).

    Exit codes: 0 = DONE, 1 = ERROR / LEASE_GRACE / STALLED (or timeout when
    ``abort_on_timeout=True``), ``EXIT_WAIT_TIMEOUT`` (124) on poll timeout,
    ``EXIT_HOST_STOPPED`` (125) when the VM becomes unreachable while still
    RUNNING. ``RETRYING`` (and legacy ``CHECKPOINT``) are non-terminal: an
    opportunistic ``sync_pods(..., once=True)`` fires once per transition into
    RETRYING, then waiting continues.

    When ``max_idle_gpu_sec > 0``, sustained GPU idleness (``max_gpu_util <=
    min_gpu_util`` with no ``log_bytes`` growth across >= 2 polls reaching
    ``max_idle_gpu_sec``) aborts the remote session as ``STALLED``.
    """
    cfg = resolve_pod_profile(profile)
    deadline = time.monotonic() + max_wait_sec

    def _finalize(final_status: str, exit_code: int, *, do_sync: bool) -> int:
        if local_dir and stop_sync_daemon and final_status not in ("RETRYING", "CHECKPOINT", "HOST_STOPPED"):
            sync_pods(host, workdir, local_dir, paths, stop=True)
        elif local_dir and do_sync:
            sync_pods(host, workdir, local_dir, paths, once=True)
        if on_finish_cmd:
            _run_finish_hook(on_finish_cmd, host=host, workdir=workdir,
                             final_status=final_status, exit_code=exit_code)
        return exit_code

    last_status = None
    last_tail_sig = ""
    poll_idx = 0
    printed = 0
    unreachable_streak = 0
    retry_sync_done = False
    idle_gpu_polls = 0
    last_log_bytes: int | None = None
    wdir_q = shlex.quote(workdir)
    if session:
        lease_rel = f"{LEASES_DIR}/{_sanitize_session_name(session)}.json"
        status_read = (
            f"if [ -f {wdir_q}/{lease_rel} ]; then cat {wdir_q}/{lease_rel}; "
            f"else cat {wdir_q}/{STATUS_FILE}; fi 2>/dev/null; "
        )
    else:
        status_read = f"cat {wdir_q}/{STATUS_FILE} 2>/dev/null; "
    probe_cmd = (
        status_read
        +
        f"printf '\\n__HARNESS_META__\\n'; "
        + ("true; " if cfg['forbid_gpu'] else
           f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
           f"--format=csv,noheader,nounits 2>/dev/null | head -4 | paste -sd ';' -; ")
        +
        f"printf '\\n__HARNESS_TAIL__\\n'; "
        f"LIVE_EVAL=$(ls -t {wdir_q}/results/external_evals/*/raw/*/lm_eval_live.log "
        f"{wdir_q}/results/external_evals/*/raw/*/*/lm_eval_live.log 2>/dev/null | head -1); "
        f"if [ -n \"$LIVE_EVAL\" ]; then tr '\\r' '\\n' < \"$LIVE_EVAL\" | grep -v '^$' | tail -n 1; fi; "
        f"tr '\\r' '\\n' < {wdir_q}/results/worker.log 2>/dev/null | grep -v '^$' | tail -n 2"
    )
    while True:
        poll_idx += 1
        ssh_unreachable = False
        gpu_meta = ""
        live_tail = ""
        try:
            result = _ssh(host, probe_cmd, check=False, timeout=15)
            full_out = result.stdout or ""
            if "__HARNESS_META__" in full_out:
                raw_part, rest = full_out.split("__HARNESS_META__", 1)
                raw = raw_part.strip()
                if "__HARNESS_TAIL__" in rest:
                    gpu_part, tail_part = rest.split("__HARNESS_TAIL__", 1)
                    gpu_meta = gpu_part.strip()
                    tail_lines = [ln.strip() for ln in tail_part.splitlines() if ln.strip()]
                    live_tail = tail_lines[-1][:160] if tail_lines else ""
            else:
                raw = full_out.strip()
            if getattr(result, "returncode", 0) == 255 and not raw:
                ssh_unreachable = True
        except (subprocess.TimeoutExpired, OSError):
            raw = ""
            ssh_unreachable = True

        if ssh_unreachable:
            unreachable_streak += 1
            if max_unreachable_polls > 0 and unreachable_streak >= max_unreachable_polls:
                local_status = None
                if local_dir:
                    local_sf = os.path.join(local_dir, STATUS_FILE)
                    try:
                        with open(local_sf, encoding="utf-8") as fh:
                            local_status = json.loads(fh.read()).get("status")
                    except (OSError, ValueError, AttributeError):
                        local_status = None
                if local_status == "DONE":
                    final = "DONE"
                elif local_status in ("ERROR", "LEASE_GRACE", "STALLED"):
                    final = local_status
                else:
                    final = "HOST_STOPPED"
                print(f"pod wait: host {host} unreachable ({unreachable_streak} consecutive "
                      f"SSH failures; VM stopped) — exiting with status={final}", flush=True)
                try:
                    report_herdr_task(
                        f'pod:{host}',
                        'error' if final in ('ERROR', 'LEASE_GRACE', 'STALLED') else 'done',
                        phase=f'pod {final}',
                        reason='pod_error' if final in ('ERROR', 'LEASE_GRACE', 'STALLED') else None,
                    )
                except Exception:
                    pass
                if final == "DONE":
                    rc = 0
                elif final in ("ERROR", "LEASE_GRACE", "STALLED"):
                    rc = 1
                else:
                    rc = EXIT_HOST_STOPPED
                return _finalize(final, rc, do_sync=False)
        else:
            unreachable_streak = 0

        status = None
        cur_log_bytes: int | None = None
        if raw:
            try:
                parsed_status = json.loads(raw)
                status = parsed_status.get("status")
                raw_lb = parsed_status.get("log_bytes")
                if isinstance(raw_lb, int):
                    cur_log_bytes = raw_lb
            except (ValueError, AttributeError):
                status = None

        if status != last_status:
            if printed < 100:
                extra = f" | gpu=[{gpu_meta}]" if gpu_meta else ""
                if live_tail:
                    extra += f" | {live_tail}"
                print(f"pod wait: status={status or 'UNKNOWN'}{extra}", flush=True)
                printed += 1
            last_status = status
            last_tail_sig = live_tail
            pod_state = {'RUNNING': 'working', 'DONE': 'done', 'RETRYING': 'working',
                         'CHECKPOINT': 'working', 'ERROR': 'error',
                         'LEASE_GRACE': 'error', 'STALLED': 'error'}.get(status or '', 'working')
            try:
                report_herdr_task(f'pod:{host}', pod_state,
                                  phase=f'pod {status or "UNKNOWN"}: {live_tail[:60]}'.rstrip(': '),
                                  reason='pod_error' if status in ('ERROR', 'STALLED') else None)
            except Exception:
                pass
        elif (gpu_meta or live_tail) and (live_tail != last_tail_sig or poll_idx % 4 == 0):
            ts = time.strftime("%H:%M:%S")
            gpu_str = f"gpu=[{gpu_meta}]" if gpu_meta else "gpu=n/a"
            tail_str = f" | {live_tail}" if live_tail else ""
            print(f"[{ts}] pod wait: {status or 'RUNNING'} | {gpu_str}{tail_str}", flush=True)
            last_tail_sig = live_tail
            if local_dir:
                try:
                    os.makedirs(os.path.join(local_dir, "results"), exist_ok=True)
                    with open(os.path.join(local_dir, "results", "pod_live.log"), "a", encoding="utf-8") as lf:
                        lf.write(f"[{ts}] {status or 'RUNNING'} | {gpu_str}{tail_str}\n")
                except OSError:
                    pass

        # Client-side GPU idle stall breaker (protects against wedged remote
        # supervisors or manual runs when GPU stays idle and logs stop growing).
        if max_idle_gpu_sec > 0 and status in (None, "RUNNING"):
            log_grew = (
                cur_log_bytes is not None
                and last_log_bytes is not None
                and cur_log_bytes > last_log_bytes
            )
            if cur_log_bytes is not None:
                last_log_bytes = cur_log_bytes
            max_util = _parse_max_gpu_util(gpu_meta)
            if log_grew:
                idle_gpu_polls = 0
            elif max_util is not None:
                if max_util <= min_gpu_util:
                    idle_gpu_polls += 1
                    idle_elapsed = (idle_gpu_polls - 1) * max(1, poll_interval_sec)
                    if idle_gpu_polls >= 2 and idle_elapsed >= max_idle_gpu_sec:
                        print(f"pod wait: GPU idle stall detected (max_gpu_util={max_util}% <= "
                              f"{min_gpu_util}% for {idle_elapsed}s across {idle_gpu_polls} "
                              f"polls) — aborting", flush=True)
                        _abort_remote_session(host, workdir, session=session,
                                              status_label="STALLED")
                        try:
                            report_herdr_task(
                                f"pod:{host}", "error",
                                phase=f"pod STALLED: gpu_util={max_util}% for {idle_elapsed}s",
                                reason="gpu_idle_stall",
                            )
                        except Exception:
                            pass
                        return _finalize("STALLED", 1, do_sync=True)
                else:
                    idle_gpu_polls = 0

        # RETRYING (and legacy CHECKPOINT) is non-terminal: opportunistic
        # sync once per transition into RETRYING, then keep waiting.
        if status in ("RETRYING", "CHECKPOINT"):
            idle_gpu_polls = 0
            if not retry_sync_done:
                retry_sync_done = True
                if local_dir:
                    sync_pods(host, workdir, local_dir, paths, once=True)
        elif status is not None:
            retry_sync_done = False

        if status in ("DONE", "ERROR", "LEASE_GRACE", "STALLED"):
            if printed < 100:
                print(f"pod wait: terminal status {status}", flush=True)
            return _finalize(status, 0 if status == "DONE" else 1, do_sync=True)

        if time.monotonic() >= deadline:
            print(f"pod wait: timeout after {max_wait_sec}s "
                  f"(last status={status or 'UNKNOWN'})", flush=True)
            if abort_on_timeout:
                _abort_remote_session(host, workdir, session=session, status_label="TIMEOUT")
                try:
                    report_herdr_task(f"pod:{host}", "error", phase="pod TIMEOUT",
                                      reason="pod_timeout")
                except Exception:
                    pass
                return _finalize("TIMEOUT", 1, do_sync=True)
            return _finalize("TIMEOUT", EXIT_WAIT_TIMEOUT, do_sync=False)
        time.sleep(max(1, poll_interval_sec))
