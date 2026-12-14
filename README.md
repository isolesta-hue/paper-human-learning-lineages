# From Internal Imitation to Wave-Physics Intelligence — Papers & Release Files (Version 2.1)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23585254.svg)](https://doi.org/10.5281/zenodo.23585254)

**isolesta-hue** (Independent Researcher)

This repository publishes the research papers and verification records of an independent research project on non-attention learners that try to improve *how* they learn — tracing four complete architectural editions of the **Helix Gold / Dami** lineage from infant-inspired internal imitation to a locked **0% Attention · 0% Softmax** wave-physics architecture (**Helix v6.0**).

- **Paper 2 (Version 2.1, 2026-12-14 — Complete Four-Edition Record: Dami v1–v3 + Helix v6.0 → Stage 4B)**: [`paper2/PAPER.md`](paper2/PAPER.md) · Korean [`paper2/PAPER_ko.md`](paper2/PAPER_ko.md) · Figures [`paper2/figures/`](paper2/figures/) (`fig1–fig7`)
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
| **Edition 4** *(Dami v4 / **Helix v6.0 → Stage 4B**, birth 2026-12-13)* | **0% Attention · 0% Softmax** wave-physics (`10 ACTIVE_CORE`) + free KO/EN decoder (`665K`) + `HelixLivingRuntime` + locked `2,632p` Encyclopedia v5 | **v6.0 8 pillars 3-Seed `3/3`** · **Stages 1–3B-7 all PASS** (Sealed CSAT `12/12`, SAT `12/12`, `0%`-retrain scaling `0%→92.9%`) · **Stage 4A 639 real public Qs `22.9%` (`93.4%` abstain)** · **Stage 4B `8/8 PASS` (`65/65` zero forgetting)** | **Engine + Living Chassis & Encyclopedia v5 Locked (`6d8c0cf`)**, documented in **`paper2/`** |

## The Three Original Learners (Sealed Exams v1–v2)
| Public name | Body | Working name (in code, records and review files) | Current status |
|---|---|---|---|
| **Helix Gold** | Edition 1 GRA → Edition 2–3 Symbolic → Edition 4 Wave-Physics (**Helix v6.0**) | Voyager ("Dami" / 다미) | **Edition 4 v6.0 Locked** (Editions 1–3 archived) |
| **Helix Teal** | Small transformer (`s1+win2+me`) | Pioneer ("Ara" / 아라) | Paused 2026-11-11 (v3 body frozen) |
| **Helix Blue** | BatonNet (`sia-conv-v27`) — brain-principle grid + hippocampus | New Horizons ("Sia" / 시아) | Paused 2026-11-11 (v3 body frozen) |

## What Is Here
| Folder | Contents |
|---|---|
| **`paper2/`** | **Version 2.1 unified paper** (`PAPER.md`, `PAPER_ko.md`, `README.md`) covering Editions 1–4 through Stage 4B (including Dami v2/v3 archival, Helix v6.0 3-seed lock, Stage 1–4B developmental & living-chassis results) and 7 verified figures (`figures/fig1–fig7`) |
| `paper1/` | Archived Paper 1.0 (`PAPER.pdf`, `PAPER.md`, `PAPER_ko.pdf`, `PAPER_ko.md`), figures, review history, and Savepoint v2 (`SAVEPOINT_v2.md`, `SAVEPOINT_v2_ko.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | Shared sealed exam generator, grader, baselines, and opened editions **v1** and **v2** (`exam/v1/`, `exam/v2/`, `exam/v2_shuffle/`) with keys |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | Graded answer sets for opened editions v1 and v2 |
| `helix_gold/` | Edition 1 code, pre-registrations, numbered findings up to 199, ledger, and `exam_grade_v1/` · `exam_grade_v2/` |
| `archive/2026-10-07/` | Earlier release-preparation drafts, superseded by Paper 1 |

Companion repositories:
- **Helix Blue (BatonNet)**: [`isolesta-hue/paper-brain-inspired-bionet`](https://github.com/isolesta-hue/paper-brain-inspired-bionet) (public)
- **Editions 2–3 working archive**: `isolesta-hue/recursive-improvement-experiment` (`claude/github-code-file-check-wf2nkg`, commit `9737f84`, private) and `isolesta-hue/shared-curriculum` (sealed exam `v3`/`v4` keys remain sealed per `Q67 (a)`, private)
- **Edition 4 / Helix v6.0 → Stage 4B working codebase**: `isolesta-hue/coord-space-ai` (tag `v6.0-locked` → commit `6d8c0cf`, private)

## Reproducing Paper 1.0 (v1 & v2)
Environment used for Paper 1.0: Python 3.11, PyTorch 2.14.0, NumPy 2.4.6, CPU only, single BLAS thread (`export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Commands for regenerating and grading `exam/v1` and `exam/v2` remain unchanged in [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) and [`paper1/PAPER.md`](paper1/PAPER.md) (Appendix B). Reproduction details for Editions 3 and 4 (through Stage 4B) are given in [`paper2/PAPER.md`](paper2/PAPER.md) (§9).

## License
- Code: MIT ([`LICENSE`](LICENSE)).
- Text, figures and records (papers, `*.md`, `*.out`, answer files): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Authorship and AI Use
The author, **isolesta-hue**, is the sole human author and is responsible for all content: research questions, core conceptual insights, pass lines, and every go/no-go or Stage-1 promotion decision. AI systems are not authors. **Claude (Anthropic, Claude Code)** implemented and ran Editions 1–3 (`Helix Gold` v1–v3, `Helix Teal`, `Helix Blue`), sealed exams v1–v4, and drafted Paper 1.0 / Savepoint v2. **Gemini / Antigravity (Google)** implemented and ran Edition 4 (`Helix v4 → v5.5 → v6.0` in `coord-space-ai`), executed the 3-seed GPU verifications and null controls, and drafted Paper 2.0 from verified repository records. **ChatGPT (OpenAI)** and **Gemini (Google)** were used for conceptual brainstorming. Every world, story, stream, and benchmark item was generated procedurally by code; no AI-authored prose was used as training material.

## Citation
- **Version 2.1 (2026-12-14)**: isolesta-hue (2026). *From Internal Imitation to Wave-Physics Intelligence: Four Editions of a Non-Attention Self-Improving Learner (Helix / Dami v1–v4, v6.0 → Stage 4B)* (Version 2.1). GitHub / Zenodo. See [`CITATION.cff`](CITATION.cff).
- **Version 1.0 (2026-10-23)**: isolesta-hue (2026). *Learning from Its Own Input: A Small Self-Tuning Learner, Its Infant-Inspired Logic, and a Sealed Exam* (Version 1.0). Zenodo. [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254).
