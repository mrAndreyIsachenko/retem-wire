# retem-wire — Zero-Dependency L7 Guard Proxy & Agent Harness for Coding Agents

[![CI](https://github.com/mrAndreyIsachenko/retem-wire/actions/workflows/ci.yml/badge.svg)](https://github.com/mrAndreyIsachenko/retem-wire/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/retem-wire.svg)](https://pypi.org/project/retem-wire/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](./pyproject.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-success.svg)](./pyproject.toml)

<p align="center">
  <img src="./assets/retem-square.svg" alt="retem-wire Sator Square terminal session" width="100%">
</p>

**Stop paying OpenRouter 3× for cold KV-caches, runaway tool-call loops, and slow-drip providers.**

`retem-wire` (CLI: `retem` / `harness`, from Latin *rētem* — *the net / wire*) is a **pure-Python (`0` dependencies)** local L7 guard proxy, transactional worktree sandbox, and FinOps control plane that sits between **any** coding agent (**OpenCode, Cline, Roo Code, Aider, Codex CLI, Continue**) and OpenRouter / vLLM / llama.cpp.

Battle-tested across **3,300+ real supervised coding runs**.

---

## Why Coding Agents Burn Time & Money on the Wire

1. **Silent KV-cache destruction on OpenRouter:** OpenRouter load-balances across providers (`Z.AI` → `SiliconFlow` → `Novita`) between turns. Different provider = cold GPU KV-cache = paying full prompt price on every step.
2. **6× provider latency spread on the exact same model:** Some providers stream at `p90 = 12s`, others stall at `p90 = 98s` behind keepalive comments (`: OPENROUTER PROCESSING`).
3. **Infinite tool loops & broken edits:** Cheap fast models (`DeepSeek Flash`, `GLM`, `Qwen`) repeat identical `read`/`edit` calls, drop top-level symbols, or emit duplicate JSON/dict keys until your dollar cap is gone.
4. **Blind FinOps:** You find out a stuck background agent burned \$4 after the fact instead of cutting it pre-dispatch at \$0.15.

---

## 10-Second Quickstart (Drop-In Proxy for Any Agent)

Requires Python 3.10+ (`0` third-party packages — starts in `<100ms` via `uvx`):

```bash
# Start local L7 Guard & FinOps Proxy on port 8787
export OPENROUTER_API_KEY="sk-or-v1-..."
uvx --from retem-wire retem serve --port 8787 --enforce-egress-guard

# Local SGLang / vLLM / llama-server Overthink Circuit-Breaker (cuts runaway <think> loops cleanly):
uvx --from retem-wire retem serve --port 8787 --upstream-mode sglang \
  --upstream-url http://127.0.0.1:30000/v1 --max-think-tokens 768

# CPU-only Bounty Pod Profile (enforces forbid_gpu=true with deterministic exit 2 if any GPU is present):
uvx --from retem-wire retem pod --profile cpu-bounty preflight --host ubuntu@<cpu-vm> --workdir /workspace

# Read-only Multi-Turn Scout & Anti-Skimming Packet Verifier ($0.00 fast-SAFE + bottom-50% tail_proof_quotes):
uvx --from retem-wire retem scout --repo . --file src/auth.py --verify-packet audit_packet.json --json

# Unified OpenRouter FinOps Attribution by Workload Tag (+ automatic HTTP 402 & reasoning.effort normalization):
uvx --from retem-wire retem stats --by-tag --days 7
```

Point **any** OpenAI- or Anthropic-compatible coding agent (`Claude Code`, `OpenCode`, `Aider`, `Cline`, `Roo Code`, `Codex CLI`) at `http://127.0.0.1:8787`:

```bash
# OpenAI wire clients (OpenCode, Aider, Cline, Roo Code, Codex CLI)
export OPENAI_BASE_URL="http://127.0.0.1:8787"
export OPENAI_API_KEY="$OPENROUTER_API_KEY"

# Anthropic wire clients (Claude Code — native /v1/messages & /v1/messages/count_tokens)
export ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
export ANTHROPIC_API_KEY="$OPENROUTER_API_KEY"
```

Every `/v1/messages`, `/chat/completions`, and `/responses` turn now gets automatic **sticky KV-cache provider pinning**, **TTFT + `<8 tok/s` slow-stream circuit breaking**, **adaptive CoT token budgets**, **wire-level secret/PHI egress blocking**, and **duplicate tool-call loop interception**.

---

## Real Production Telemetry (`3,328` Supervised Runs)

Run `retem` (or `harness`) for the interactive TUI cockpit, or `retem tui --non-interactive` in scripts:

```text
Harness Control Plane  |  Canary: ok  |  SLO: healthy (Pass 82% · Clean@1 74%)

  OpenRouter Provider Latency
╭───────────────────────────────────┬────────────────┬───────┬────────┬────────┬─────────╮
│ Model                             │ Provider       │ Calls │    p50 │    p90 │     p99 │
├───────────────────────────────────┼────────────────┼───────┼────────┼────────┼─────────┤
│ deepseek/deepseek-v4.1-flash-1017 │ CoreWeave      │   188 │  3.59s │ 12.82s │  32.28s │
│ deepseek/deepseek-v4.1-flash-1017 │ Krea           │    49 │  5.02s │ 11.01s │  36.45s │
│ deepseek/deepseek-v4.1-flash-1017 │ Morph          │   517 │  4.53s │ 16.77s │  51.25s │
│ z-ai/glm-5.3-flash                │ Z.AI           │   500 │ 11.66s │ 59.19s │ 150.53s │
│ z-ai/glm-5.3-flash                │ SiliconFlow    │    76 │  9.25s │ 61.66s │ 150.08s │
╰───────────────────────────────────┴────────────────┴───────┴────────┴────────┴─────────╯
[1..8] select run  [d] diff  [e] escalate (GLM-5.3)  [a] apply patch  [x] revert  [h] html report  [q] quit
```

### Two-Tier Cascade Economics (`DeepSeek Flash` → `GLM-5.3`)
- **Tier 1 (`deepseek/deepseek-v4.1-flash-1017`, \$0.02 / \$0.20 per 1M):** Closes routine implementation & test batches in `~75s` for **~\$0.01–\$0.02/task**.
- **Tier 2 (`z-ai/glm-5.3` / `deepseek-v4-pro`, automatic `--escalate`):** Rescues hard multi-file edge cases with expanded step/cost budgets and compact test-failure handoff.

---

## How It Works

```mermaid
flowchart LR
    Agent["Coding Agent CLI\n(OpenCode / Aider / Cline / Codex)"] -->|"POST /chat/completions"| Proxy
    subgraph Proxy["Local L7 Guard Proxy (retem-wire — 0 deps)"]
        G1["AST · Dict-Key · Conflict · SQL Preflight\n+ Secret/PHI Egress Blocker"] --> G2
        G2["Loop & Stale-Read Compactor\n(duplicate tool calls + context trimming)"] --> G3
        G3["Sticky KV-Cache Router & Circuit Breaker\n(20s TTFT + <8 tok/s demotion + Adaptive CoT)"]
    end
    Proxy -->|"Pinned healthy provider"| OR["OpenRouter / vLLM / llama.cpp"]
    Proxy -.->|"OTLP spans"| OTel["Arize Phoenix / Local Trace Tree"]
    Proxy -.->|"SQLite WAL ledger"| Doc["retem doctor / stats / export-dataset"]
```

---

## Mode 2: Transactional Sandboxed Worker CLI (`OpenCode`)

When paired with `opencode`, `retem` (also aliased as `harness`) acts as a full transactional batch supervisor with `flock` path locking, isolated `git worktree` execution, macOS Seatbelt test sandboxing, cross-family diff critic, and pre-dispatch FinOps settlement:

```bash
# Install globally
pip install retem-wire

# 1. Run a scoped coding task with automatic pytest verification (no JSON needed)
retem quick -d ./my-repo \
  -f src/parser.py \
  -r tests/test_parser.py \
  -t tests/test_parser.py \
  -p "Support trailing commas in parse_Mapping() without breaking existing edge cases." \
  --worktree

# 2. Inspect latest run, view colorized diff, or revert cleanly via SHA-256 CAS snapshots
retem inspect @latest
retem diff @latest
retem revert @latest

# 3. Resume a blocked task on the smart tier with failure digest handoff
retem resume @last-failed --escalate

# 4. Launch interactive TUI cockpit (or export self-contained HTML report)
retem                          # auto-opens interactive cockpit in a TTY (`[1..8]`, `[d]` diff, `[e]` escalate)
retem doctor --report-html retem_report.html

# 5. Export clean SFT / DPO / GRPO trajectories & contrastive probes back into tenet-lab
retem export-dataset --state-dir ~/.local/share/agent-harness/state --mode dpo --clean-only -o dpo.jsonl
```

---

## Companion Ecosystem (`RETEM · EDERE · TENET · EREME · METER`)

```text
R E T E M
E D E R E
T E N E T
E R E M E
M E T E R
```

- **[tenet-lab](https://github.com/mrAndreyIsachenko/tenet-lab)** (`tenet`) — **Weights:** training-free subspace weight surgery, LoRA export & quantization foundry (`3B–125B`). Serve local `Tenet` checkpoints behind `retem serve --upstream-mode vllm`, and feed `retem export-dataset` DPO/probe runs back into `tenet-lab`.
- **[retem-wire](https://github.com/mrAndreyIsachenko/retem-wire)** (`retem` / `harness`) — **Wire:** zero-dep L7 guard proxy, worktree sandbox & FinOps control plane for coding agents.
- **[meter-scan](https://github.com/mrAndreyIsachenko/meter-scan)** (`meter`) — **Web:** Lighthouse-style agent readiness scanner for the external web.
- **[ereme-box](https://github.com/mrAndreyIsachenko/ereme-box)** (`ereme`) & **[edere-eval](https://github.com/mrAndreyIsachenko/edere-eval)** (`edere`) — **Sandbox & Patch Evaluation** primitives.

---

## Deep-Dive Documentation & Development

- Full subsystem reference (`H-1` through `H-100` internals, wire schemas, replay simulator, GPU pod supervisor): **[docs/architecture.md](./docs/architecture.md)**
- Run the test suite locally:
  ```bash
  git clone https://github.com/mrAndreyIsachenko/retem-wire.git
  cd retem-wire
  uv venv && uv pip install -e ".[dev]"
  HARNESS_OS_SANDBOX=off .venv/bin/pytest -q
  ```

## License

[MIT](./LICENSE) © Andrey Isachenko
