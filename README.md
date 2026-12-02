# Agent Harness — Zero-Dependency L7 Guard Proxy & FinOps Sandbox for Coding Agents

[![CI](https://github.com/mrAndreyIsachenko/agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/mrAndreyIsachenko/agent-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](./pyproject.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-success.svg)](./pyproject.toml)

**Stop paying OpenRouter 3× for cold KV-caches, runaway tool-call loops, and slow-drip providers.**

`agent-harness` (`opencode-harness`) is a **pure-Python (`0` dependencies)** local L7 MITM proxy and transactional worker supervisor that sits between **any** coding agent (**OpenCode, Cline, Roo Code, Aider, Codex CLI, Continue**) and OpenRouter / vLLM / llama.cpp.

Battle-tested across **3,300+ real supervised coding runs**.

---

## Why Coding Agents Burn Time & Money on the Wire

1. **Silent KV-cache destruction on OpenRouter:** OpenRouter load-balances across providers (`Z.AI` → `SiliconFlow` → `Novita`) between turns. Different provider = cold GPU KV-cache = paying full prompt price on every step.
2. **6× provider latency spread on the exact same model:** Some providers stream at `p90 = 12s`, others stall at `p90 = 98s` behind keepalive comments (`: OPENROUTER PROCESSING`).
3. **Infinite tool loops & broken edits:** Cheap fast models (`DeepSeek Flash`, `GLM`, `Qwen`) repeat identical `read`/`edit` calls, drop top-level symbols, or emit duplicate JSON/dict keys until your dollar cap is gone.
4. **Blind FinOps:** You find out a stuck background agent burned \$4 after the fact instead of cutting it pre-dispatch at \$0.15.

---

## 10-Second Quickstart (Drop-In Proxy for Any Agent)

Requires Python 3.10+ (`0` third-party packages — starts in `0.2s` via `uvx`):

```bash
# Start local L7 Guard & FinOps Proxy on port 8787
export OPENROUTER_API_KEY="sk-or-v1-..."
uvx --from git+https://github.com/mrAndreyIsachenko/agent-harness harness serve --port 8787 --enforce-egress-guard
```

Point **any** OpenAI-compatible coding agent (`OpenCode`, `Aider`, `Cline`, `Roo Code`, `Codex CLI`) at `http://127.0.0.1:8787`:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8787"
export OPENAI_API_KEY="$OPENROUTER_API_KEY"
```

Every `/chat/completions` and `/responses` turn now gets automatic **sticky KV-cache provider pinning**, **TTFT + `<8 tok/s` slow-stream circuit breaking**, **adaptive CoT token budgets**, **wire-level secret/PHI egress blocking**, and **duplicate tool-call loop interception**.

---

## Real Production Telemetry (`3,328` Supervised Runs)

Measured live via `harness doctor` across real repository tasks:

| Model | OpenRouter Provider | Calls | p50 | p90 | p99 | Slow (`>=60s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `deepseek/deepseek-v4.1-flash-1017` | **CoreWeave** | 181 | **3.58s** | **12.82s** | **32.28s** | **0** |
| `deepseek/deepseek-v4.1-flash-1017` | **Morph** | 294 | **4.22s** | **16.76s** | **51.25s** | 2 |
| `deepseek/deepseek-v4.1-flash-1017` | **Krea** | 39 | **4.40s** | **11.01s** | **36.45s** | **0** |
| `z-ai/glm-5.3-flash` | Z.AI | 249 | 10.76s | 68.75s | 145.69s | 27 |
| `z-ai/glm-5.3-flash` | SiliconFlow | 44 | 8.53s | 98.61s | 159.32s | 10 |

### Two-Tier Cascade Economics (`DeepSeek Flash` → `GLM-5.3`)
- **Tier 1 (`deepseek/deepseek-v4.1-flash-1017`, \$0.02 / \$0.20 per 1M):** Closes routine implementation & test batches in `~75s` for **~\$0.01–\$0.02/task**.
- **Tier 2 (`z-ai/glm-5.3` / `deepseek-v4-pro`, automatic `--escalate`):** Rescues hard multi-file edge cases with expanded step/cost budgets and compact test-failure handoff.

---

## How It Works

```mermaid
flowchart LR
    Agent["Coding Agent CLI\n(OpenCode / Aider / Cline / Codex)"] -->|"POST /chat/completions"| Proxy
    subgraph Proxy["Local L7 Guard Proxy (harness.proxy — 0 deps)"]
        G1["AST · Dict-Key · Conflict · SQL Preflight\n+ Secret/PHI Egress Blocker"] --> G2
        G2["Loop & Stale-Read Compactor\n(duplicate tool calls + context trimming)"] --> G3
        G3["Sticky KV-Cache Router & Circuit Breaker\n(20s TTFT + <8 tok/s demotion + Adaptive CoT)"]
    end
    Proxy -->|"Pinned healthy provider"| OR["OpenRouter / vLLM / llama.cpp"]
    Proxy -.->|"OTLP spans"| OTel["Arize Phoenix / Local Trace Tree"]
    Proxy -.->|"SQLite WAL ledger"| Doc["harness doctor / stats / export-dataset"]
```

---

## Mode 2: Transactional Sandboxed Worker CLI (`OpenCode`)

When paired with `opencode`, `harness` acts as a full transactional batch supervisor with `flock` path locking, isolated `git worktree` execution, macOS Seatbelt test sandboxing, cross-family diff critic, and pre-dispatch FinOps settlement:

```bash
# Install locally for development or CLI supervision
uv tool install git+https://github.com/mrAndreyIsachenko/agent-harness

# 1. Run a scoped coding task with automatic pytest verification (no JSON needed)
harness quick -d ./my-repo \
  -f src/parser.py \
  -r tests/test_parser.py \
  -t tests/test_parser.py \
  -p "Support trailing commas in parse_Mapping() without breaking existing edge cases." \
  --worktree

# 2. Inspect latest run, view unified diff, or revert cleanly via SHA-256 CAS snapshots
harness inspect @latest
harness diff @latest
harness revert @latest

# 3. Resume a blocked task on the smart tier with failure digest handoff
harness resume @last-failed --escalate

# 4. Check rolling SLOs, provider p50/p90 latency, and unsettled ledgers
harness doctor

# 5. Export clean SFT / DPO / GRPO trajectories from your own coding runs
harness export-dataset --state-dir ~/.local/share/agent-harness/state --mode dpo --clean-only -o dpo.jsonl
```

---

## Feature Highlights

| Capability | What It Does |
| :--- | :--- |
| **Sticky KV-Cache + Slow-Drip Breaker** | Pins the first fast `HTTP 200` provider per model; demotes `429`/`5xx`, `>20s` TTFT, and `<8 tok/s` zombie streams while letting active `45 tok/s` code writes run up to `240s`. |
| **Polyglot AST & Egress Guards** | Catches Python `SyntaxError`, duplicate dict keys, dropped top-level symbols, merge markers, non-readonly SQL, and accidental API-key/PHI leaks before the next turn fires. |
| **Transactional Worktrees & CAS Revert** | Isolates concurrent multi-agent waves in `.worktrees/`, preserves `.venv` symlinks, and snapshots exact pre/post SHA-256 bytes for lossless `harness revert`. |
| **Zero-Dep OTel & Dataset Exporter** | Built-in OTLP JSON/Protobuf exporter for Arize Phoenix (`harness trace`) plus one-command `SFT` / `DPO` / `GRPO` trajectory export from real coding sessions. |

---

## Deep-Dive Documentation & Development

- Full subsystem reference (`H-1` through `H-100` internals, wire schemas, replay simulator, GPU pod supervisor): **[docs/architecture.md](./docs/architecture.md)**
- Run the 495-test suite locally:
  ```bash
  git clone https://github.com/mrAndreyIsachenko/agent-harness.git
  cd agent-harness
  uv venv && uv pip install -e ".[dev]"
  HARNESS_OS_SANDBOX=off .venv/bin/pytest -q
  ```

## License

[MIT](./LICENSE) © Andrey Isachenko
