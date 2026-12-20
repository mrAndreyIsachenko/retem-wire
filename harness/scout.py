"""Read-only multi-turn scout and anti-skimming packet verifier (stdlib only)."""
from __future__ import annotations
import json, os, re, subprocess, urllib.request
from pathlib import Path

__all__ = ["enforce_file_coverage", "verify_tail_proof_quotes", "execute_readonly_queries",
           "fast_safe_precheck", "verify_scout_packet", "run_scout"]
_NON_CODE_EXTENSIONS = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc",
                                  ".png", ".jpg", ".svg", ".gif", ".lock"})
_COMMENT_PREFIXES = ("#", "//", "--", "/*", "*", "*/", "<!--", ";")


def _norm_rel(path: str) -> str:
    rel = str(path).replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    return rel


def _resolve_safe_repo_path(repo_dir: Path, rel_path: str) -> Path:
    root = Path(repo_dir).resolve()
    resolved = (root / rel_path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"path escapes repo_dir: {rel_path}")
    return resolved


def enforce_file_coverage(audited_files: list[str], expected_files: list[str]) -> list[str]:
    audited = {_norm_rel(item) for item in (audited_files or [])}
    return sorted(r for r in {_norm_rel(f) for f in (expected_files or [])} if r not in audited)


def verify_tail_proof_quotes(tail_proof_quotes: dict[str, str], repo_dir: Path,
                             expected_files: list[str], *, min_non_ws_chars: int = 12) -> list[str]:
    quotes, errors = tail_proof_quotes or {}, []
    for raw_rel in expected_files or []:
        rel = _norm_rel(raw_rel)
        quote = quotes.get(rel)
        if quote is None:
            quote = quotes.get("./" + rel)
        try:
            text = _resolve_safe_repo_path(repo_dir, rel).read_text(encoding="utf-8")
        except (OSError, ValueError, UnicodeDecodeError):
            errors.append(f"{rel}: missing or invalid bottom-50% tail_proof_quote")
            continue
        lines = text.splitlines()
        tail_text = "\n".join(lines[len(lines) // 2:])
        if len("".join(text.split())) < min_non_ws_chars:
            ok = isinstance(quote, str) and (
                (not text.strip() and not quote.strip()) or
                (bool(quote.strip()) and any(quote.strip() == ln.strip() for ln in lines if ln.strip())))
        else:
            ok = (isinstance(quote, str) and len("".join(quote.split())) >= min_non_ws_chars
                  and quote.strip() in tail_text)
        if not ok:
            errors.append(f"{rel}: missing or invalid bottom-50% tail_proof_quote")
    return errors


def execute_readonly_queries(repo_dir: Path, queries: list[dict], *, max_lines_per_read: int = 420,
                             max_total_chars: int = 44000) -> list[dict]:
    repo, results, remaining = Path(repo_dir), [], max_total_chars

    def _emit(item: dict) -> None:
        nonlocal remaining
        out = item.get("output")
        if isinstance(out, str) and remaining >= 0:
            if len(out) > remaining:
                item["output"], item["truncated"] = out[:remaining], True
            remaining -= len(item.get("output", ""))
        results.append(item)

    for query in queries or []:
        if not isinstance(query, dict):
            _emit({"op": "unknown", "error": "unsupported_readonly_op:invalid_query"})
            continue
        op = str(query.get("op") or "")
        try:
            if op == "read":
                rel = str(query.get("path") or "")
                target = _resolve_safe_repo_path(repo, rel)
                start = int(query.get("start_line") or 1)
                end = query.get("end_line")
                if end is None:
                    end = max_lines_per_read if start == 1 else start + max_lines_per_read - 1
                lo = max(0, start - 1); hi = min(int(end), lo + max_lines_per_read)
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                chunk = [f"{i + 1}: {ln}" for i, ln in enumerate(lines[lo:hi], start=lo)]
                _emit({"op": op, "path": rel, "output": "\n".join(chunk)})
            elif op == "grep":
                pattern, rel = str(query.get("pattern") or ""), query.get("path")
                if rel:
                    _resolve_safe_repo_path(repo, str(rel))
                lines, is_git = [], (repo / ".git").exists()
                if is_git:
                    cmd = ["git", "-C", str(repo), "grep", "-n", "-I", "--", pattern]
                    if rel:
                        cmd += ["--", str(rel)]
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode in (0, 1):
                        lines = proc.stdout.splitlines()[:60]
                    else:
                        is_git = False
                if not is_git:
                    rx = re.compile(pattern)
                    base = _resolve_safe_repo_path(repo, str(rel)) if rel else repo
                    paths = [base] if base.is_file() else sorted(base.rglob("*"))
                    for path in paths:
                        if not path.is_file() or ".git" in path.parts:
                            continue
                        try:
                            content = path.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            continue
                        for idx, line in enumerate(content.splitlines(), start=1):
                            if rx.search(line):
                                lines.append(f"{path.relative_to(repo).as_posix()}:{idx}:{line}")
                                if len(lines) >= 60:
                                    break
                        if len(lines) >= 60:
                            break
                _emit({"op": op, "pattern": pattern, "output": "\n".join(lines)})
            elif op == "list_dir":
                rel = str(query.get("path") or ".")
                target = _resolve_safe_repo_path(repo, rel)
                names = []
                for entry in sorted(target.iterdir(), key=lambda p: p.name):
                    names.append(entry.name + ("/" if entry.is_dir() else ""))
                    if len(names) >= 200:
                        break
                _emit({"op": op, "path": rel, "output": "\n".join(names)})
            elif op == "git_blame":
                rel = str(query.get("path") or "")
                _resolve_safe_repo_path(repo, rel)
                start = int(query.get("start_line") or query.get("start") or 1)
                end = int(query.get("end_line") or query.get("end") or start + 119)
                proc = subprocess.run(
                    ["git", "-C", str(repo), "blame", "-L", f"{start},{end}", "--porcelain", "--", rel],
                    capture_output=True, text=True, check=False)
                output = "\n".join(proc.stdout.splitlines()[:120])
                if proc.returncode != 0:
                    output = subprocess.run(
                        ["git", "-C", str(repo), "log", "-n", "5", "--oneline", "--", rel],
                        capture_output=True, text=True, check=False).stdout.strip()
                _emit({"op": op, "path": rel, "output": output})
            else:
                _emit({"op": op, "error": f"unsupported_readonly_op:{op}"})
        except (OSError, ValueError, re.error, subprocess.SubprocessError) as exc:
            _emit({"op": op, "error": str(exc)})
    return results


def fast_safe_precheck(repo_dir: Path, files: list[str]) -> tuple[bool, str]:
    if not files:
        return (False, "")
    for raw in files:
        rel = _norm_rel(raw)
        if Path(rel).suffix.lower() in _NON_CODE_EXTENSIONS:
            continue
        try:
            target = _resolve_safe_repo_path(Path(repo_dir), rel)
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        except (OSError, ValueError):
            return (False, "")
        if any(ln.strip() and not ln.strip().startswith(_COMMENT_PREFIXES) for ln in lines):
            return (False, "")
    return (True, "non_executable_or_docs_only")


def verify_scout_packet(packet: dict, repo_dir: Path, expected_files: list[str]) -> dict:
    packet = packet if isinstance(packet, dict) else {}
    missing = enforce_file_coverage(list(packet.get("audited_files") or []), expected_files)
    tail_errors = verify_tail_proof_quotes(
        dict(packet.get("tail_proof_quotes") or {}), Path(repo_dir), expected_files)
    verdict = str(packet.get("verdict") or "UNKNOWN").upper()
    passed = not missing and not tail_errors and verdict in ("SAFE", "CANDIDATE", "SURVIVOR")
    return {"passed": passed, "verdict": verdict, "missing_files": missing,
            "tail_quote_errors": tail_errors, "cost_usd": 0.0}


def _local_digest(repo_dir: Path, files: list[str]) -> dict:
    audited, quotes = [], {}
    for raw in files or []:
        rel = _norm_rel(raw); audited.append(rel)
        try:
            lines = _resolve_safe_repo_path(repo_dir, rel).read_text(
                encoding="utf-8", errors="replace").splitlines()
        except (OSError, ValueError):
            quotes[rel] = ""; continue
        tail = [ln for ln in lines[len(lines) // 2:] if ln.strip()]
        quotes[rel] = tail[-1].strip() if tail else (lines[-1].strip() if lines else "")
    return {"audited_files": audited, "tail_proof_quotes": quotes}


def _extract_json(text: str) -> dict | None:
    if not isinstance(text, str):
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _initial_preview(repo_dir: Path, files: list[str]) -> str:
    chunks = []
    for raw in files or []:
        rel = _norm_rel(raw)
        try:
            lines = _resolve_safe_repo_path(repo_dir, rel).read_text(
                encoding="utf-8", errors="replace").splitlines()[:120]
        except (OSError, ValueError):
            continue
        chunks.append(f"### {rel}\n" + "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines, 1)))
    return "\n\n".join(chunks)[:44000]


def run_scout(repo_dir: Path, files: list[str], *, verify_packet_path: Path | None = None,
              fast_safe: bool = True, queries_json: list[dict] | None = None,
              upstream_url: str | None = None, api_key: str | None = None,
              model: str | None = None, max_rounds: int = 3) -> dict:
    repo = Path(repo_dir)
    if verify_packet_path is not None:
        payload = json.loads(Path(verify_packet_path).read_text(encoding="utf-8"))
        return verify_scout_packet(payload, repo, files)
    if queries_json is not None:
        results = execute_readonly_queries(repo, queries_json)
        return {"passed": True, "verdict": "QUERIES_EXECUTED", "results": results, "cost_usd": 0.0}
    if fast_safe and fast_safe_precheck(repo, files)[0]:
        return {"passed": True, "verdict": "SAFE", "reason": "non_executable_or_docs_only",
                "audited_files": list(files), "rounds": 0, "cost_usd": 0.0}
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not upstream_url and not key:
        digest = _local_digest(repo, files)
        return {"passed": True, "verdict": "PACKET_READY", "audited_files": digest["audited_files"],
                "tail_proof_quotes": digest["tail_proof_quotes"], "rounds": 0, "cost_usd": 0.0}
    url = (upstream_url or "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
    system = ("You are a read-only code security scout. Request at most one JSON object per turn. "
              "For more lookups emit {\"queries\":[{\"op\":\"read|grep|list_dir|git_blame\",...}]}. "
              "When done emit {\"verdict\":\"SAFE|CANDIDATE\",\"audited_files\":[...],"
              "\"tail_proof_quotes\":{\"file\":\"exact bottom-50% quote\"},\"findings\":[]}.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "Files: " + json.dumps(list(files or []))
                 + "\n\n" + _initial_preview(repo, files)}]
    rounds, final_packet = 0, None
    for _ in range(max(1, int(max_rounds))):
        rounds += 1
        body = json.dumps({"model": model or "openrouter/deepseek/deepseek-v4.1-flash-1017",
                           "messages": messages, "temperature": 0}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            content = ""
        parsed = _extract_json(content)
        if parsed is None:
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": "Return valid JSON only."}]
            continue
        if "verdict" in parsed:
            final_packet = parsed; break
        queries = parsed.get("queries") or []
        results = execute_readonly_queries(repo, queries) if queries else []
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": "Query results:\n" + json.dumps(results)[:44000]}]
    if final_packet is None:
        return {"passed": False, "verdict": "NO_PACKET", "missing_files": [],
                "tail_quote_errors": ["scout did not emit a verifiable packet"],
                "rounds": rounds, "cost_usd": 0.0}
    verified = verify_scout_packet(final_packet, repo, files)
    verified["rounds"] = rounds
    verified["findings"] = final_packet.get("findings") or []
    return verified
