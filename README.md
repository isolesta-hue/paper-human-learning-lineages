# Waves Embrace All — Helix / Dami Non-Attention Wave-Physics AI Papers, Open-Source Code & Ara Wave-Bridge MCP (Version 4.0)

[![DOI v4.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25565289.svg)](https://doi.org/10.5281/zenodo.25565289) [![Hugging Face Models](https://img.shields.io/badge/HuggingFace-Weights%20(320M%20%26%2063M)-yellow)](https://huggingface.co/isolesta/dami-prism-field-2.0) [![Live Demo Space](https://img.shields.io/badge/HuggingFace-Live%20Demo%20Space-blue)](https://huggingface.co/spaces/isolesta/dami-studio-prism-field) [![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b)](https://ko-fi.com/isolesta)

**isolesta-hue** (Independent Researcher)

This repository publishes the research papers, verification records, **Edition 4 open-source codebase (`coord_space_ai/`)**, and **100% offline `Ara Wave-Bridge MCP`** of an independent research project on non-attention learners that try to improve *how* they learn — tracing four complete architectural editions of the **Helix Gold / Dami** lineage from infant-inspired internal imitation to a locked **0% Attention · 0% Softmax** single-wave-field architecture (**Prism-Field 2.0 / `v16.0-320M`**).

- **Paper 2 (Version 4.0, 2026-12-23 — *Waves Embrace All*: Dami v1–v4 · `Prism-Field 2.0` · `5×` Scaling Law `320M` · 7-Benchmark Blind Baselines `7,429`Q · `Dami Studio 2.1` · `Ara Wave-Bridge MCP` & Three-Lineage Roadmap)**: [`paper2/PAPER.md`](paper2/PAPER.md) · Korean [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · Figures [`paper2/figures/`](paper2/figures/) (`fig1–fig12`)
- **Open-Source Code & `Dami Studio 2.1` (`coord_space_ai/`)**: [`coord_space_ai/README.md`](coord_space_ai/README.md) · Pure Rust SIMD `ABI 8090` (`crates/helix_core_rs/`) · Verification suites (`28/28 PASS`)
- **Offline `Ara Wave-Bridge MCP` (`v2.1.0`, for any LLM/SLM)**: [`coord_space_ai/MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md) — 100% local `stdio` JSON-RPC 2.0 (`7` wave–particle tools incl. `RMSNorm` + `Micro-Veto` + `Cross-Hopfield` multi-hop recall, `0%` network telemetry)
- **Base Checkpoints (`v16.0-320M` & `v15.0-63M`, Hugging Face)**: [isolesta/dami-prism-field-2.0](https://huggingface.co/isolesta/dami-prism-field-2.0)
- **Interactive Live Demo (`Dami Studio 2.1`, Hugging Face Space)**: [isolesta/dami-studio-prism-field](https://huggingface.co/spaces/isolesta/dami-studio-prism-field)
- **Support Independent Research**: [Ko-fi (`ko-fi.com/isolesta`)](https://ko-fi.com/isolesta)
- **Paper 1 (Version 1.0, 2026-10-23 — Edition 1 & Sealed Exam v1, archived unchanged)**: [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([Markdown](paper1/PAPER.md)) · Korean [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([Markdown](paper1/PAPER_ko.md))
- **Savepoint v2 (Version 1.1, 2026-11-05 — Sealed Exam v2 addendum)**: [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) (Korean: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md))
- **Archived copy and DOI**: Zenodo, [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254) (Version 1.0; each later GitHub release receives its own DOI).
- 한국어 안내: [`README_ko.md`](README_ko.md)

## Research Arc in One Glance (Editions 1 → 4)
| Edition | Core Idea | Key Result | Status |
|---|---|---|---|
| **Edition 1** *(Helix Gold v1 / Dami v1)* | Internal imitation (memory first, input = answer), bag-of-moments GRA, closed method loop (`+0.050`) | Own world `0.90–1.00`; **Sealed Exams v1 / v2 / v3: `0/10`** (honest non-transfer diagnosed) | Published in **`paper1/`** (`v1.0–v1.1`) |
| **Edition 2** *(Dami v2, Findings 214–244)* | Shape+instance+position perception, ordered phonological reading, lift-scored books (37 flags) | **Sealed Exam v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`**, all 7 baselines `0/10`; `0.022` outside hand-built flags | Documented in **`paper2/`** |
| **Edition 3** *(Dami v3, Findings 245–409)* | Nested 6-space scene graph, 15 defs & 7 machine-checked axioms, 234-rule schema library, Wake-Sleep synthesis | **Sealed Exam v4: `10/10 (24/27)` without word meanings**; 11 withheld physics laws re-synthesized; 44 Grade-1 worlds ~`1.000`; reached 96-switch symbolic ceiling | **Formally archived 2026-12-10** (`9737f84`), recorded in **`paper2/`** |
| **Edition 4** *(Dami v4 / **Prism-Field 2.0 · `v16.0-320M`**, Steps 1–32, birth 2026-12-13)* | **0% Attention · 0% Softmax · 0-BP** single continuous wave field (`Prism-Field 2.0`) + UV–IR 8-band White-Light Prism Bus (`'Self'` `0°`, Faraday Lock, AC Power Factor) + 9-Octave Parseval (`Rust ABI 8090`) + **5-Tier Matryoshka (`4GB PC → 320M → 1.0B`)** + `WaveProprioceptionMonitor` & `WaveHealthGate (6/6)` + **`Dami Studio 2.1` (`B0` Firewall, 6 Allowlist Tools, 4-Primitive `VisualOutputBoard`)** + **Offline `Ara Wave-Bridge MCP`** | **v6.0 3-Seed `3/3`** · **`v16.0-320M` `5×` Scaling (`off_diag 0.481→0.268`, `Ded18 16/18=88.9%★`, `AV 32/32=100%★`, `28ms/sent` pure GPU)** · **7-Bench Blind `7,429`Q (`D139_clean 100%`, `Laser Lock 38/38`, `~0.08%` Chinchilla budget baseline)** · **Studio 2.1 + `VisualOutputBoard` + `Ara MCP` (`28/28 PASS`, `Open-Book 12/12`, `B0 6/6`, `AST 8/8`)** | **Version 4.0 Open-Source Code & MCP Released (`CC BY-NC 4.0`)**, documented in **`paper2/`** & **`coord_space_ai/`** |

## The Three Original Learners (Sealed Exams v1–v2)
| Public name | Body | Working name (in code, records and review files) | Current status |
|---|---|---|---|
| **Helix Gold** | Edition 1 GRA → Edition 2–3 Symbolic → Edition 4 Wave-Physics (**Helix v6.0**) | Voyager ("Dami" / 다미) | **Edition 4 v6.0 Locked** (Editions 1–3 archived) |
| **Helix Teal** | Small transformer (`s1+win2+me`) | Pioneer ("Ara" / 아라) | Paused 2026-11-11 (v3 body frozen) |
| **Helix Blue** | BatonNet (`sia-conv-v27`) — brain-principle grid + hippocampus | New Horizons ("Sia" / 시아) | Paused 2026-11-11 (v3 body frozen) |

## What Is Here
| Folder | Contents |
|---|---|
| **`coord_space_ai/`** | **NEW (v4.0)**: Complete Edition 4 / `Prism-Field 2.0` open-source Python codebase (`src/coord_space/`), pure Rust SIMD core (`crates/helix_core_rs/`, `ABI 8090`), **`Dami Studio 2.1`** (`VisualOutputBoard` + OBS `/board` + `B0` firewall), reproducible verification scripts (`28/28 PASS`), and **100% offline local `stdio` `Ara Wave-Bridge MCP`** ([`MCP_ARA_WAVE_BRIDGE.md`](coord_space_ai/MCP_ARA_WAVE_BRIDGE.md)) |
| **`paper2/`** | **Version 4.0 unified paper (*Waves Embrace All*)** (`PAPER.md`, `PAPER_ko.md`, `README.md`) covering Editions 1–4 through **Steps 14–32** (`White-Light Prism Bus`, `Prism-Field 2.0`, `v16.0-320M` `5×` Scaling Law, 7-Benchmark Blind Baselines `7,429`Q, `Dami Studio 2.1`, `Ara Wave-Bridge MCP`, Three-Lineage Roadmap) and 12 verified figures (`figures/fig1–fig12`) |
| `paper1/` | Archived Paper 1.0 (`PAPER.pdf`, `PAPER.md`, `PAPER_ko.pdf`, `PAPER_ko.md`), figures, review history, and Savepoint v2 (`SAVEPOINT_v2.md`, `SAVEPOINT_v2_ko.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | Shared sealed exam generator, grader, baselines, and opened editions **v1** and **v2** (`exam/v1/`, `exam/v2/`, `exam/v2_shuffle/`) with keys |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | Graded answer sets for opened editions v1 and v2 |
| `helix_gold/` | Edition 1 code, pre-registrations, numbered findings up to 199, ledger, and `exam_grade_v1/` · `exam_grade_v2/` |
| `archive/2026-10-07/` | Earlier release-preparation drafts, superseded by Paper 1 |

Companion repositories:
- **Helix Blue (BatonNet)**: [`isolesta-hue/paper-brain-inspired-bionet`](https://github.com/isolesta-hue/paper-brain-inspired-bionet) (public)
- **Editions 2–3 working archive**: `isolesta-hue/recursive-improvement-experiment` (`claude/github-code-file-check-wf2nkg`, commit `9737f84`, private) and `isolesta-hue/shared-curriculum` (sealed exam `v3`/`v4` keys remain sealed per `Q67 (a)`, private)
- **Edition 4 / Prism-Field 2.0 open-source release**: included directly in [`coord_space_ai/`](coord_space_ai/) (working research archive remains private; personal `.helixmem` memories and large weights are excluded from public releases)

## Reproducing Paper 1.0 (v1 & v2)
Environment used for Paper 1.0: Python 3.11, PyTorch 2.14.0, NumPy 2.4.6, CPU only, single BLAS thread (`export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Commands for regenerating and grading `exam/v1` and `exam/v2` remain unchanged in [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) and [`paper1/PAPER.md`](paper1/PAPER.md) (Appendix B). Reproduction details for Editions 3 and 4 (through Stage 4B) are given in [`paper2/PAPER.md`](paper2/PAPER.md) (§9).

## License (Non-Commercial Research Only)
- Code: **Non-Commercial Research License** ([`LICENSE`](LICENSE)) — academic, educational, and personal non-commercial research only.
- Text, figures and records (papers, `*.md`, `*.out`, answer files): **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**.
- Personal episodic memory files (`.helixmem`), private offline archives (`.helixlib`/`.helixdb`), and personal question notebooks are strictly excluded from public release (`All Rights Reserved`).

## Authorship and AI Use
The author, **isolesta-hue**, is the sole human author and is responsible for all content: research questions, core conceptual insights, pass lines, and every go/no-go or Stage-1 promotion decision. AI systems are not authors. **Claude (Anthropic, Claude Code)** implemented and ran Editions 1–3 (`Helix Gold` v1–v3, `Helix Teal`, `Helix Blue`), sealed exams v1–v4, and drafted Paper 1.0 / Savepoint v2. **Gemini / Antigravity (Google)** implemented and ran Edition 4 (`Helix v4 → v6.0 → Prism-Field 2.0 v16.0-320M` & `Dami Studio 2.1` + `Ara Wave-Bridge MCP` across Steps 1–32, including native Rust core `ABI 8090`, 7-benchmark blind evaluations, and all local/cloud verifications & null controls) and drafted Paper 2.0–4.0 from verified repository records. **ChatGPT (OpenAI)** and **Gemini (Google)** were used for conceptual brainstorming. Procedural worlds and sensory benchmarks were generated by seeded code, alongside open-license public datasets under strict `0%` LLM distillation and `0%` blind-sealed leakage rules.

## Citation
- **Version 4.0 (2026-12-23)**: isolesta-hue (2026). *Waves Embrace All: Helix — A Zero-Attention, Zero-Softmax, Zero-Backpropagation Complex-Wave Architecture for Lifelong Autonomous Learning (Editions 1–4, v6.0 → Prism-Field 2.0 & 320M Scaling Law, Steps 1–32)* (Version 4.0). Zenodo. [10.5281/zenodo.25565289](https://doi.org/10.5281/zenodo.25565289). See [`CITATION.cff`](CITATION.cff).
- **Version 1.0 (2026-10-23)**: isolesta-hue (2026). *Learning from Its Own Input: A Small Self-Tuning Learner, Its Infant-Inspired Logic, and a Sealed Exam* (Version 1.0). Zenodo. [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254).
