# Ara Wave-Bridge MCP — Offline Complex-Wave Plugin for Existing LLMs & SLMs

**`ara-wave-bridge-mcp`** is a **100% open-source, 100% offline local `stdio` JSON-RPC 2.0** Model Context Protocol (MCP) server built from Dami's `Prism-Field 2.0` complex-wave engine (`0% Attention · 0% Softmax · 0% eval() · 0% network telemetry`).

It serves as the practical bridge toward the planned **Ara-Next (Wave–Particle Hybrid)** lineage: allowing existing Transformer LLMs and local SLMs (Claude, GPT, Gemini, Ollama, llama.cpp, etc.) to immediately invoke complex-wave memory, `180° ANC` contradiction detection, `B0` prompt-injection auditing, and coordinate-space algebraic verification without retraining.

---

## Exposed Tools (5 Auditable Local Tools)

| Tool Name | Function | Core Principle |
| :--- | :--- | :--- |
| `wave_memory_store` | Stores a key–content entry into a complex-wave hologram slot | `0-BP` complex phase superposition + automatic **Crick Reverse-Hebbian** orthogonalization |
| `wave_memory_recall` | Retrieves top-K memories from the complex wave field | Multi-octave complex inner-product resonance (`0% Attention`) |
| `wave_contradiction_anc` | Compares two statements for alignment, orthogonality, or contradiction | **`180° ANC` phase-inversion detection** (`cos < -0.25` → `CONTRADICTION_180_ANC`) |
| `wave_b0_security_audit` | Audits external text/tool output for prompt injection or exfiltration | **`B0` ultraviolet firewall** (`5` attack classes, `180°` phase block, `UNTRUSTED_DATA` isolation) |
| `wave_geomath_verify` | Verifies arithmetic expressions & linear equations (`3x + 5 = 20`) | Pure coordinate-space AST/algebraic verification (**`0% eval()` / `0% exec()`**) |

---

## Running & Connecting to an MCP Client

### Standalone Test (CLI `stdio` JSON-RPC 2.0)
```bash
cd coord_space_ai
PYTHONPATH=src python -m coord_space.mcp.ara_wave_bridge_mcp
```

### MCP Client Configuration (Example: Claude Desktop / Cursor / Antigravity)
```json
{
  "mcpServers": {
    "ara-wave-bridge": {
      "command": "python",
      "args": ["-m", "coord_space.mcp.ara_wave_bridge_mcp"],
      "env": {
        "PYTHONPATH": "/ABSOLUTE/PATH/TO/paper-human-learning-lineages/coord_space_ai/src"
      }
    }
  }
}
```

> **Security Guarantee**: The server reads **only** from `stdin`, writes JSON-RPC responses to `stdout`, makes **zero** outbound network requests, performs **zero** filesystem mutations outside explicit memory objects, and never calls `eval()` or `exec()`.
