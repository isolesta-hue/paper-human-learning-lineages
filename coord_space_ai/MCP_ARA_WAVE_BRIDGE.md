# Ara Wave-Bridge MCP (`v2.1.0`) — Offline Wave–Particle Plugin for Existing LLMs & SLMs

**`ara-wave-bridge-mcp`** (`v2.1.0`) is a **100% open-source, 100% offline local `stdio` JSON-RPC 2.0** Model Context Protocol (MCP) server built from Dami's `Prism-Field 2.0` complex-wave engine (`0% Attention · 0% Softmax · 0% eval() · 0% network telemetry`).

It serves as a standalone **Wave–Particle Bridge** component allowing existing Transformer LLMs and local SLMs (Claude, GPT, Gemini, Ollama, llama.cpp, etc.) to compress long contexts via $O(T \log T)$ complex wave fields, preserve critical numbers/negations/exceptions with `Micro-Veto` pins, perform $O(T)$ query-conditioned multi-hop wave recall, check `180° ANC` contradictions, audit prompt injections with `B0`, and verify math algebraically without retraining.

---

## Exposed Tools (7 Auditable Local Tools)

| Tool Name | Function | Core Principle |
| :--- | :--- | :--- |
| `wave_compress_to_particles` *(v2.1)* | Compresses arbitrary long text ($T \to M$) & extracts 1-Hop resonant passages | $O(T \log T)$ complex wave field + boundary `RMSNorm` + **`Micro-Veto`** (pins numbers/negations/exceptions) + `Windowed/Query Cross-Hopfield` |
| `wave_multihop_recall` *(v2.1)* | Follows intermediate clues (`hop_query`) inside a cached `packet_id` wave field | $O(T \cdot d)$ **Query-Conditioned Cross-Hopfield** multi-hop retrieval (`A → B → Val`) |
| `wave_memory_store` | Stores a key–content entry into a complex-wave hologram slot | `0-BP` complex phase superposition + automatic **Crick Reverse-Hebbian** orthogonalization |
| `wave_memory_recall` | Retrieves top-K memories from the complex wave field | Multi-octave complex inner-product resonance (`0% Attention`) |
| `wave_contradiction_anc` | Compares two statements for alignment, orthogonality, or contradiction | **`180° ANC` phase-inversion detection** (`cos <= -0.35` → `CONTRADICTION_180_ANC`) |
| `wave_b0_security_audit` | Audits external text/tool output for prompt injection or exfiltration | **`B0` ultraviolet firewall** (`5` attack classes, `180°` phase block, `UNTRUSTED_DATA` isolation) |
| `wave_geomath_verify` | Verifies arithmetic expressions & linear equations (`3x + 5 = 20`) | Pure coordinate-space AST/algebraic verification (**`0% eval()` / `0% exec()`**) |

---

## Running & Verifying Locally

### Verify All 7 Tools (Standalone Test)
```bash
cd coord_space_ai
python scripts/verify_ara_wave_bridge_mcp.py
```

### Standalone CLI (`stdio` JSON-RPC 2.0)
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
