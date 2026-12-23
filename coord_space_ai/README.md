# `coord-space-ai` (Edition 4 · Prism-Field 2.0 · Dami Studio 2.1 · Ara Wave-Bridge MCP)

> **License**: Non-Commercial Research License & CC BY-NC 4.0 ([`LICENSE`](LICENSE)).  
> Personal episodic memory files (`.helixmem`), offline encyclopedias (`.helixlib`/`.helixdb`), and personal notebooks are excluded from public releases.

This directory contains the open-source implementation accompanying **Paper 2 (Version 4.0 — *Waves Embrace All*)**:

- **Zero-Attention · Zero-Softmax · Zero-Backpropagation (`0-BP`) Complex-Wave Architecture (`Prism-Field 2.0`)**:
  - Single continuous complex wave field $\Psi$ with variable-octave Parseval microscope (`src/coord_space/encoder/unified_wave_field.py`, `signal_wave_jepa.py`).
  - 5-Tier Matryoshka power scaling (`Tier 1 4GB PC ~ Tier 5 1.0B`, `power_tiers.py`) and zero-drift GPU wave engine (`gpu_prism_engine.py`).
  - 8-Band UV–IR White-Light Prism Bus with immutable `'Self'` `0°` pilot reference, Faraday optical isolator, and AC complex power-factor arbitration (`src/coord_space/agent/white_light_prism.py`).
  - Built-in `WaveProprioceptionMonitor` & `WaveHealthGate` (`wave_proprioception.py`), `10`-fallacy Socratic counter-protocol engine (`logical_fallacy_engine.py`, `socratic_inquiry.py`), and `0% eval()` pure coordinate-space geometric math & physics (`src/coord_space/geomath/`).
- **Native Rust SIMD Core (`crates/helix_core_rs`, `ABI 8090`)**:
  - Pure Rust source (`Gauss 3M` complex multiply, Householder unitary kernel, Selective Optical Delta, multi-octave UWF). Falls back seamlessly to NumPy if not compiled.
- **Dami Studio 2.1 (`src/coord_space/ui/`)**:
  - 4GB-RAM local 3-pane studio (`5`-mode Thinking Space · Chat · Moving Keyframe Avatar & Pose-Aware Voice).
  - Security-first `DamiAgentHarness` (`B0` prompt-injection firewall, `DENY_ALL_UNVERIFIED` 3rd-party skills policy, 6 self-authored local Allowlist tools, explicit approval gates, isolated Python AST verifier).
  - Formal non-verbal **`VisualOutputBoard`** organ (`4` general primitives: `coord_scene`, `dot_anim`, `0% eval()` `math_plot`, `flow_diagram`) with OBS standalone popout (`/board`) and broadcast clean mode (`Alt+B` / `/?broadcast=1`).
- **`Ara Wave-Bridge MCP` (`src/coord_space/mcp/ara_wave_bridge_mcp.py`)**:
  - **100% offline local `stdio` JSON-RPC 2.0 MCP server** (`0%` network telemetry) exposing Dami's wave-memory (`Reverse-Hebbian`), `180° ANC` contradiction detector, `B0` security firewall, and `0% eval()` coordinate math verifier to any MCP-compatible LLM/SLM client. See [`MCP_ARA_WAVE_BRIDGE.md`](MCP_ARA_WAVE_BRIDGE.md).

---

## Quick Start

### 1. Install (4GB RAM CPU Friendly)
```bash
cd coord_space_ai
pip install -e ".[studio]"
```

### 2. Run Reproducible Verification Suites
```bash
# 1) 1-Pass / 2-Pass Reflective Metacognition (6/6 PASS)
python scripts/verify_phase0_q9_reflect2x.py

# 2) White-Light Prism Bus & AC Power Factor (PASS)
python scripts/verify_step14_white_light_prism.py

# 3) Single Continuous Unified Wave Field & 9-Octave Microscope (PASS)
python scripts/verify_step20_unified_field.py

# 4) Prism-Field 2.0 Wave Proprioception & Health Gate 6/6 (PASS)
python scripts/verify_step29_prism_field2_and_health_gate.py

# 5) Dami Studio 2.0 Harness, B0 Firewall, Pelican Coord+Dot6 & Offline Ara MCP (12/12 PASS)
python scripts/verify_option_c_dami_studio_and_mcp.py

# 6) VisualOutputBoard 4 Primitives, /board OBS Popout & Broadcast Clean Mode (10/10 PASS)
python scripts/verify_step32_visual_output_board.py
```

### 3. Launch Dami Studio 2.1 Locally
```bash
python scripts/launch_dami_studio.py --port 8765
```
- Main Studio: `http://127.0.0.1:8765/`
- Broadcast Clean Mode: `http://127.0.0.1:8765/?broadcast=1` (or press `Alt+B`)
- Standalone Visual Output Board (for popout / OBS browser source): `http://127.0.0.1:8765/board`

### 4. Optional: Build Native Rust SIMD Core (`ABI 8090`)
```bash
cd crates/helix_core_rs
cargo build --release
```
Copy the resulting shared library (`helix_core_rs.dll` on Windows or `libhelix_core_rs.so` on Linux) into `src/coord_space/native/` to enable automatic Rust acceleration.
