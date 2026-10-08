---
name: cad-macro-automator
description: >-
  Headless automation driver for blackbox and external CAD systems. Formulates robust, parameterized macro scripts, controls headless CLI/IPC/REST bridge daemons, parses machine-readable telemetry and error hints, and handles execution timeouts and retries.
license: MIT
metadata:
  version: v1
---

# CAD Macro Automator & IPC Driver Skill

When a CAD engine is a closed binary without accessible source code, agents must interact with it through **idempotent macro automation** and **IPC/REST bridge daemons**.

---

## 🛠 Core Responsibilities

1. **Structured Request Construction**: Formatting clean JSON-RPC / REST payloads matching the tool's machine-readable spec.
2. **Error Translation & Self-Healing**: Catching cryptic blackbox error messages (e.g. `Boolean non-manifold input`, `Exit code 139`) and automatically retrying with compensated geometry:
   - Dilation by $+0.05\text{ mm}$ to resolve coplanar coincidence.
   - Decimation to reduce edge count.
   - Slicing sub-components individually.
3. **Watchdog & Process Control**: Ensuring headless CAD subprocesses do not hang or deadlock during heavy CSG boolean calculations.

---

## 🚀 Bundled Tool: `bridge_client.py`

This skill includes an automation client in `scripts/bridge_client.py` for communicating with running CAD bridge servers:

```powershell
python scripts/bridge_client.py --port 8765 status
python scripts/bridge_client.py --port 8765 topology
python scripts/bridge_client.py --port 8765 section Z 5.0
python scripts/bridge_client.py --port 8765 section X 0.0 --flip
python scripts/bridge_client.py --port 8765 solidify
python scripts/bridge_client.py --port 8765 plug "Housing" --plug-only
```

---

## 📋 Telemetry Contract Schema

When interfacing with a CAD daemon or blackbox API, always enforce JSON responses:

```json
{
  "status": "ok | queued | error",
  "action": "fill_cavity",
  "result": {
    "is_watertight": true,
    "shell_count": 1,
    "face_count": 4820
  },
  "error": null
}
```
