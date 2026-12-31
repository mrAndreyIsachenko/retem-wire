# Security Policy & Coordinated Vulnerability Disclosure (`retem-wire`)

## 1. Reporting a Vulnerability in `retem-wire` / `agent-harness`

If you discover a security vulnerability in `retem-wire` (proxy egress guards, FinOps budget enforcement, sandbox task validation, or remote pod lifecycle scripts), please **do not open a public GitHub issue**.

- **Preferred channel:** GitHub [Private Vulnerability Reporting](https://github.com/mrAndreyIsachenko/retem-wire/security/advisories/new) on this repository.
- **Direct contact:** [`andrey.isachenko@tenet-lab.org`](mailto:andrey.isachenko@tenet-lab.org)
- **Response SLA:** Initial triage acknowledgement within **48 hours**; verified remediation patch and advisory timeline within **7 days**.

Supported versions receiving security updates: `retem-wire >= 0.4.1` (`main` branch and latest PyPI release).

## 2. Security Scope

High-priority security boundaries in `retem-wire` include:
- Secret/PHI egress scrubbing and read-only SQL enforcement in `OpenRouterGuardProxy`.
- Sandboxed task manifest path validation (`files`, `read_only_files`, and ephemeral git worktrees).
- Remote pod SSH command quoting, atomic multi-lease files (`results/.pod_leases/*.json`), and deterministic fail-closed exit codes.
