# `coord-space-ai` (Version 5.0 · Prism-Field 3.5 · Ara v2.5 · Sia v2.2 · DAS Studio 3.5 · Ara Wave-Bridge MCP v2.1.0)

> **License**: Non-Commercial Research License & CC BY-NC 4.0 ([`LICENSE`](LICENSE)).  
> Personal episodic memory files (`.helixmem`), offline encyclopedias (`.helixlib`/`.helixdb`), and personal notebooks are excluded from public releases.

This directory contains the complete three-lineage open-source implementation accompanying **Paper 2 (Version 5.0 — *Waves Embrace All: Prism-Field 3.5 & Three-Lineage Post-Attention AI*)**:

- **Lineage 1 — Dami `Prism-Field 3.5+` (`v17.0 / v17.1`, `0% Attention · 0% Softmax`)**:
  - All 11 spatial, geometric, topological, optical, and category-theoretic operators (`P1–P11`): `spatial_geometry_operators.py`, `spatial_geometry_torch.py`, `spatial_geometry_track2_*.py`, `spatial_geometry_track3_*.py`, unified `prism_field_35.py`, plus `unified_wave_field.py`, `signal_wave_jepa.py`, `gpu_prism_engine.py`, `white_light_prism.py`, `wave_proprioception.py`, and `0% eval()` `geomath/`.
- **Lineage 2 — Sia `v2.0 / v2.1 / v2.2` (`0% Attention · 0% Softmax · 0% Backprop`)**:
  - 3D toroidal memristor lattice (`512 → 64,000` neurons), `2×2×2` Dale tiles, Honeybee `k-WTA`, 3 decoupled local rules, wireless 4-chemical bus (`DA · ACh · NE · 5-HT`), 2-channel retinal film → post-cycle dopamine terrain erosion (`src/coord_space/sia/`).
- **Lineage 3 — Ara `v2.1 / v2.4 / v2.5` (Wave–Particle Symplectic Hybrid)**:
  - Dami `PF 3.5` Stage-1 wave cortex + `Hopfield–Fourier` Wave-to-Particle Bridge (`Micro-Veto` + `2-Hop` Cross-Hopfield + `P10` optical lens) + Stage-3 `SymplecticSphericalGQABlock` (`1.000×` RMS) (`src/coord_space/ara/`).
- **Cross-Lineage Mutual Fusion Core (`src/coord_space/cross_lineage_fusion.py`)**:
  - Shared wireless `(ACh, NE)` controller, scale-invariant `z-score` head fusion, and `0-BP` Honeybee `k-WTA` continual episodic overlay (`100%/100%` zero forgetting across all 3 lineages!).
- **Native Rust SIMD Core (`crates/helix_core_rs`, `ABI 8090`)** & **Free Google Colab GPU Notebooks (`notebooks/`)**.
- **DAS Studio 3.5 (`src/coord_space/ui/`)**:
  - 4-tab switcher (`Dami · Ara · Sia · 3-Model Simultaneous Trio`), 3-sister avatars & distinct voices, `B0` firewall, 6 self-authored Allowlist tools, isolated AST verifier, and formal 4-primitive **`VisualOutputBoard`** (`/board` OBS popout + broadcast clean mode).
- **`Ara Wave-Bridge MCP v2.1.0` (`src/coord_space/mcp/ara_wave_bridge_mcp.py`)**:
  - **100% offline local `stdio` JSON-RPC 2.0 MCP server** (`7` wave–particle tools, `0%` network telemetry). See [`MCP_ARA_WAVE_BRIDGE.md`](MCP_ARA_WAVE_BRIDGE.md).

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

# 7) Ara 2.1 Wave-Particle Hybrid & 3-Hop Routing (8/8 PASS)
python scripts/verify_ara_2_hybrid.py

# 8) Sia 2.0 0-BP 3D Neuromorphic Memristor Brain (7/7 PASS)
python scripts/verify_sia_2_brain.py

# 9) DAS Studio 3.5 Three-Lineage Orchestrator, Trio Mode & Colab Notebooks (8/8 PASS)
python scripts/verify_studio_3_three_lineages.py

# 10) Offline Ara Wave-Bridge MCP v2.1.0 (7 Tools, 6/6 PASS)
python scripts/verify_ara_wave_bridge_mcp.py
```

### 3. Launch DAS Studio 3.5 Locally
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
