# Waves Embrace All — Three-Lineage Post-Attention AI (`Prism-Field 3.5` Dami `v17.1` · Symplectic Wave–Particle Ara `v2.5` · `0%` Backprop `64K`-Neuron Sia `v2.2`), `DAS Studio 3.5` & Offline `Ara Wave-Bridge MCP` (Version 5.0)

[![DOI (Always Latest)](https://zenodo.org/badge/DOI/10.5281/zenodo.23585253.svg)](https://doi.org/10.5281/zenodo.23585253) [![Hugging Face Models](https://img.shields.io/badge/HuggingFace-Weights%20(320M%20%26%2063M)-yellow)](https://huggingface.co/isolesta/dami-prism-field-2.0) [![Live Demo Space](https://img.shields.io/badge/HuggingFace-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/isolesta/dami-studio-prism-field) [![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b)](https://ko-fi.com/isolesta)

**isolesta-hue** (Independent Researcher)

This repository publishes the research papers, verification records, **Version 5.0 Three-Lineage open-source codebase (`coord_space_ai/`)**, **`DAS Studio 3.5`**, free Google Colab T4 GPU notebooks, and **100% offline `Ara Wave-Bridge MCP v2.1.0`** of an independent research project on post-attention learners that improve *how* they learn — tracing four historical editions of the **Dami** lineage through **Season 4 Three-Lineage Grand Unification**: **Dami `v17.1` (`Prism-Field 3.5`, `0% Attention · 0% Softmax`)**, **Ara `v2.5` (Symplectic Wave–Particle Hybrid)**, and **Sia `v2.2` (`0% Attention · 0% Softmax · 0% Backprop` `64,000`-neuron 3D memristor brain)**.

- **Paper 2 (Version 5.0, 2026-12-27 — *Waves Embrace All*: Dami v1–v4 · `Prism-Field 3.5 (P1–P11)` · Symplectic `Ara v2.5` · `0-BP` `64K`-N `Sia v2.2` · Cross-Lineage Mutual Fertilization across `7,429`Q 7-Benchmarks, Steps 1–36)**: [`paper2/PAPER.md`](paper2/PAPER.md) · Korean [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · Figures [`paper2/figures/`](paper2/figures/) (`fig1–fig12`)
- **Open-Source Three-Lineage Codebase & `DAS Studio 3.5` (`coord_space_ai/`)**: [`coord_space_ai/README.md`](coord_space_ai/README.md) · Pure Rust SIMD `ABI 8090` (`crates/helix_core_rs/`) · Colab GPU Notebooks (`notebooks/`) · Verification suites (**`55/55 ALL PASS`**)
- **Offline `Ara Wave-Bridge MCP` (`v2.1.0`, for any LLM/SLM)**: [`coord_space_ai/MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md) — 100% local `stdio` JSON-RPC 2.0 (`7` wave–particle tools incl. `RMSNorm` + `Micro-Veto` + `Cross-Hopfield` multi-hop recall, `0%` network telemetry)
- **Base Checkpoints (`v16.0-320M` & `v15.0-63M`, Hugging Face)**: [isolesta/dami-prism-field-2.0](https://huggingface.co/isolesta/dami-prism-field-2.0)
- **Minimal Chat-Only Demo (Hugging Face Space)**: [isolesta/dami-studio-prism-field](https://huggingface.co/spaces/isolesta/dami-studio-prism-field)
- **Support Independent Research**: [Ko-fi (`ko-fi.com/isolesta`)](https://ko-fi.com/isolesta)
- **Paper 1 (Version 1.0, 2026-10-23 — Edition 1 & Sealed Exam v1, archived unchanged)**: [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([Markdown](paper1/PAPER.md)) · Korean [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([Markdown](paper1/PAPER_ko.md))
- **Savepoint v2 (Version 1.1, 2026-11-05 — Sealed Exam v2 addendum)**: [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) (Korean: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md))
- **Permanent Concept DOI (Always Latest Version)**: Zenodo [10.5281/zenodo.23585253](https://doi.org/10.5281/zenodo.23585253) *(automatically resolves to the latest release; prior snapshots: v4.0 `10.5281/zenodo.25565289`, v1.0 `10.5281/zenodo.23585254`)*.
- 한국어 안내: [`README_ko.md`](README_ko.md)

## Version 5.0 Grand Three-Lineage Scorecard (`7,429`-Q Bare Backbones · `D139_clean = True` · `0%` LLM Distillation)
| Lineage & Version | Core Invariant | Scale / T4 Train | **Sealed `CSAT·SAT 908`Q** | `MMLU` / `KMMLU` | `ARC-C` / `TruthfulQA` | `HellaSwag` / `WinoGrande` | **`7,429`Q Force (`Best Head`)** | Stability / `0-BP` Continual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dami `v17.1`** (`PF 3.5+`) | `0% Attn · 0% Softmax` | `33.6M` / `17.9m` | `20.93%` (`v17.0` `21.48%`) | `26.49%` / `24.27%` | `22.35%` / `25.21%` (`v17.0` **`27.66%`**) | `28.90%` (`v17.0` **`30.40%`**) / `50.59%` | **`29.12%`** (`Bi 29.68%`) | `8L RMS 1.028×` · `500×=1.000` · **`100%/100%`** |
| **Ara `v2.5`** (`SympTF`) | `PF 3.5` + Symplectic TF | `38.2M` / `26.4m` | **`23.24%` ★** (**`CSAT 23.08%`**) | `25.61%` (`321M` `26.75%`) / `24.18%` | `23.46%` (`v2.4` **`26.88%` ★**) / **`Cr 32.31%` ★** | `Cr 27.40%` / `49.25%` (`v2.3` `51.46%`) | `27.90%` (**`Cr 29.43%`**) | **`8L RMS 1.000×` ★** · `500×=1.000` · **`100%/100%`** |
| **Sia `v2.2`** (`64K-N`) | **`0% Attn · 0% Softmax · 0% BP`** | `62.3M` syn / **`2.3m`** | `21.92%` (`20.66%`/`26.21%`) | `26.67%` (`T2` **`28.68%` ★**) / **`26.58%` ★** | `21.76%` / `23.99%` (`HP 34.2%`) | `Cr 28.90%` / **`54.06%` ★** | **`29.86%` ★** (`Bi 29.87%`) | **`σ=0.9968`** · `500×=1.000` · **`0-Replay 100%/100%`** |

## Research Arc in One Glance (Editions 1 → 4 & Version 5.0 Three-Lineage Unification)
| Stage | Core Idea | Key Result | Status |
|---|---|---|---|
| **Edition 1** *(Dami v1, historical `Helix Gold v1`)* | Internal imitation (memory first, input = answer), bag-of-moments GRA, closed method loop (`+0.050`) | Own world `0.90–1.00`; **Sealed Exams v1 / v2 / v3: `0/10`** (honest non-transfer diagnosed) | Published in **`paper1/`** (`v1.0–v1.1`) |
| **Edition 2** *(Dami v2, Findings 214–244)* | Shape+instance+position perception, ordered phonological reading, lift-scored books (37 flags) | **Sealed Exam v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`**, all 7 baselines `0/10`; `0.022` outside hand-built flags | Documented in **`paper2/`** |
| **Edition 3** *(Dami v3, Findings 245–409)* | Nested 6-space scene graph, 15 defs & 7 machine-checked axioms, 234-rule schema library, Wake-Sleep synthesis | **Sealed Exam v4: `10/10 (24/27)` without word meanings**; 11 withheld physics laws re-synthesized; 44 Grade-1 worlds ~`1.000`; reached 96-switch symbolic ceiling | **Formally archived 2026-12-10** (`9737f84`), recorded in **`paper2/`** |
| **Edition 4 & Season 4** *(**Dami `v17.1` · Ara `v2.5` · Sia `v2.2 64K-N`**, Steps 1–36)* | **Three-Lineage Post-Attention Architecture**: `Prism-Field 3.5 (P1–P11)` + `SymplecticSphericalGQABlock` wave–particle hybrid (`Ara v2.5`) + `0% Backprop` 3D memristor tri-rule wireless-chemical brain (`Sia v2.2`) + Cross-Lineage Mutual Fertilization + **`DAS Studio 3.5`** + **Offline `Ara Wave-Bridge MCP v2.1.0`** | **v6.0 3-Seed `3/3`** · **`v16.0-320M` `5×` Scaling (`Ded18 88.9%★`, `AV 100%★`)** · **P1–P11 Space Transforms (`XOR 100%`, `SU(2) 100%`, `Yoneda 8-step 79.2%`, `P10 Lens 90.5%`)** · **Equal-Footing `7,429`Q (`Sia 29.86%★`, `Ara CSAT·SAT 23.24%★`, `Dami 29.12%`, all 3 `100%/100%` `0-BP` continual)** · **`55/55 ALL PASS`** | **Version 5.0 Three-Lineage Open-Source Code, Colab Notebooks & MCP Released (`CC BY-NC 4.0`)** |

## The Three Lineages (From Sealed Exams v1–v2 → Version 5.0 Unification)
| Agent | Historical Origin (`v1–v2`) | Version 5.0 Architecture (`coord_space_ai/`) | Current Status |
|---|---|---|---|
| **Dami (다미)** | Voyager (`Helix Gold`) — Ed.1 GRA → Ed.2–3 Symbolic → Ed.4 Wave-Physics | **`Prism-Field 3.5` (`v17.1`, `P1–P11`)** — `0% Attention · 0% Softmax` complex wave field | **Active & Released (`v5.0`)** |
| **Ara (아라)** | Pioneer (`Helix Teal`) — small transformer (`s1+win2+me`, paused v3) | **`Ara v2.5` (`SympTF`)** — `PF 3.5` wave front-end + Hopfield–Fourier bridge + Symplectic Spherical TF | **Revived & Released (`v5.0`)** |
| **Sia (시아)** | New Horizons (`Helix Blue`) — `BioNet` (`sia-conv-v27`, paused v3) | **`Sia v2.2` (`64,000N`)** — **`0% Attention · 0% Softmax · 0% Backprop`** 3D memristor lattice + 4-chemical wireless bus | **Revived & Released (`v5.0`)** |

## What Is Here
| Folder | Contents |
|---|---|
| **`coord_space_ai/`** | **Updated (v5.0)**: Complete Three-Lineage open-source Python codebase (`Dami Prism-Field 3.5`, `Ara v2.5 SympTF`, `Sia v2.2 64K-N`, `cross_lineage_fusion.py`), pure Rust SIMD core (`crates/helix_core_rs/`, `ABI 8090`), **`DAS Studio 3.5`** (3-sister single/group chat + 3-split Thinking Space + `VisualOutputBoard` + `B0` firewall), reproducible verification scripts (**`55/55 ALL PASS`**), 2 free Google Colab T4 notebooks (`notebooks/`), and **100% offline local `stdio` `Ara Wave-Bridge MCP v2.1.0`** ([`MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md)) |
| **`paper2/`** | **Version 5.0 unified paper (*Waves Embrace All*)** (`PAPER.md`, `PAPER_ko.md`, `README.md`) covering Editions 1–4 through **Steps 1–36** (including **§8B Three-Lineage Unification, `Prism-Field 3.5 (P1–P11)`, `Ara v2.5`, `Sia v2.2 64K-N`, & Grand Scorecard**) and 12 verified figures (`figures/fig1–fig12`) |
| `paper1/` | Archived Paper 1.0 (`PAPER.pdf`, `PAPER.md`, `PAPER_ko.pdf`, `PAPER_ko.md`), figures, review history, and Savepoint v2 (`SAVEPOINT_v2.md`, `SAVEPOINT_v2_ko.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | Shared sealed exam generator, grader, baselines, and opened editions **v1** and **v2** (`exam/v1/`, `exam/v2/`, `exam/v2_shuffle/`) with keys |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | Graded answer sets for opened editions v1 and v2 |
| `helix_gold/` | Edition 1 code, pre-registrations, numbered findings up to 199, ledger, and `exam_grade_v1/` · `exam_grade_v2/` |
| `archive/2026-10-07/` | Earlier release-preparation drafts, superseded by Paper 1 |

Companion repositories:
- **Early BioNet (`Sia v1`)**: [`isolesta-hue/paper-brain-inspired-bionet`](https://github.com/isolesta-hue/paper-brain-inspired-bionet) (public)
- **Editions 2–3 working archive**: `isolesta-hue/recursive-improvement-experiment` (`claude/github-code-file-check-wf2nkg`, commit `9737f84`, private) and `isolesta-hue/shared-curriculum` (sealed exam `v3`/`v4` keys remain sealed per `Q67 (a)`, private)
- **Version 5.0 Three-Lineage open-source release**: included directly in [`coord_space_ai/`](coord_space_ai/) (working research archive remains private; personal `.helixmem` memories and large weights are excluded from public releases)

## Reproducing Paper 1.0 (v1 & v2) & Version 5.0 (`55/55 PASS`)
- **Version 5.0 (`coord_space_ai/`)**: See [`coord_space_ai/README.md`](coord_space_ai/README.md) for quickstart commands (`DAS Studio 3.5`, `55/55` standalone tests, `Ara Wave-Bridge MCP v2.1.0`, and Colab T4 GPU notebooks).
- **Paper 1.0 (`exam/v1`, `exam/v2`)**: Python 3.11, PyTorch 2.14.0, NumPy 2.4.6, CPU only, single BLAS thread (`export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Commands remain unchanged in [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) and [`paper1/PAPER.md`](paper1/PAPER.md) (Appendix B). Reproduction details for Editions 3–4 and Season 4 are given in [`paper2/PAPER.md`](paper2/PAPER.md) (§9).

## License (Non-Commercial Research Only)
- Code: **Non-Commercial Research License** ([`LICENSE`](LICENSE)) — academic, educational, and personal non-commercial research only.
- Text, figures and records (papers, `*.md`, `*.out`, answer files): **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**.
- Personal episodic memory files (`.helixmem`), private offline archives (`.helixlib`/`.helixdb`), and personal question notebooks are strictly excluded from public release (`All Rights Reserved`).

## Authorship and AI Use
The author, **isolesta-hue**, is the sole human author and is responsible for all content: research questions, core conceptual insights, pass lines, and every go/no-go or Stage-1 promotion decision. AI systems are not authors. **Claude (Anthropic, Claude Code)** implemented and ran Editions 1–3 (`Dami` v1–v3, early `Ara`/`Sia`), sealed exams v1–v4, and drafted Paper 1.0 / Savepoint v2. **Gemini / Antigravity (Google)** implemented and ran Edition 4 & Season 4 Three-Lineage Unification (`Prism-Field 2.0 → 3.5` `Dami v17.1`, `Ara v2.1–v2.5`, `Sia v2.0–v2.2 64K-N`, `DAS Studio 3.5`, `Ara Wave-Bridge MCP v2.1.0`, native Rust core `ABI 8090`, 7-benchmark blind evaluations, and all local/cloud verifications & null controls across Steps 1–36) and drafted Paper 2.0–5.0 from verified repository records. **ChatGPT (OpenAI)** and **Gemini (Google)** were used for conceptual brainstorming. Procedural worlds and sensory benchmarks were generated by seeded code, alongside open-license public datasets under strict `0%` LLM distillation and `0%` blind-sealed leakage rules.

## Citation
- **Latest Version (Permanent Concept DOI, Always Current)**: isolesta-hue (2026). *Waves Embrace All: Three-Lineage Post-Attention AI — Prism-Field 3.5 (Dami v17.1), Symplectic Wave–Particle Hybrid (Ara v2.5), and Zero-Backpropagation 64K-Neuron Memristor Brain (Sia v2.2), Steps 1–36* (Version 5.0). Zenodo. [10.5281/zenodo.23585253](https://doi.org/10.5281/zenodo.23585253). See [`CITATION.cff`](CITATION.cff).
- **Version 4.0 (2026-12-23)**: isolesta-hue (2026). *Waves Embrace All (Version 4.0)*. Zenodo. [10.5281/zenodo.25565289](https://doi.org/10.5281/zenodo.25565289).
- **Version 1.0 (2026-10-23)**: isolesta-hue (2026). *Learning from Its Own Input: A Small Self-Tuning Learner, Its Infant-Inspired Logic, and a Sealed Exam* (Version 1.0). Zenodo. [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254).
