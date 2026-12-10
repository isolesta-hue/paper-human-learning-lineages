# From Internal Imitation to Wave-Physics Intelligence: Four Editions of a Non-Attention Self-Improving Learner (Helix / Dami v1–v4)

**isolesta-hue** (Independent Researcher)

Version 2.0 — 2026-12-10. This manuscript updates and extends Paper 1.0 ([`../paper1/PAPER.md`](../paper1/PAPER.md), Zenodo DOI [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254)) and Savepoint v2 ([`../paper1/SAVEPOINT_v2.md`](../paper1/SAVEPOINT_v2.md)) with the complete four-edition trajectory of the **Helix Gold / Dami** lineage: Edition 1 (bag-of-moments internal imitation and sealed exams v1–v3), Edition 2 (structural redesign and sealed exam v4), **Edition 3 (general symbolic scene-graph logic, 409 findings, sealed exam v4 10/10, and formal archival upon hitting the symbolic-switch ceiling)**, and **Edition 4 / Helix v6.0 Base Locked (0% Attention, 0% Softmax, wave-physics + acoustic memory + Bat Sonar CFAR + GPU shader Early-Z/DoF, locked across 8 pillars over 3 seeds with 100% permutation null-control verification)**. Written with AI assistance (see §9 Authorship and AI-use statement).

---

## Abstract

In Paper 1.0 (Version 1.0, 2026-10-23), we introduced **Helix Gold (Dami Edition 1)**, a small learner built around infant internal imitation (memory first, input = answer, closed self-tuning method layer), and honestly reported its failure to transfer to a shared sealed exam (**0/10** criteria passed on editions v1, v2, and v3). We traced that failure to structural roots: bag-of-moments pairing without word order or object-type sharing, and sentence-frame statistics outvoting visual scenes.

This paper records the three subsequent architectural editions that resolved that non-transfer, exposed a deeper symbolic ceiling, and led to a locked **0% Attention · 0% Softmax** differentiable wave-physics base architecture (**Helix v6.0**):

1. **Edition 2 (Dami v2, Findings 214–244)** replaced bag-of-moments with shape-instance-position perception, ordered phonological (Korean coda) reading, and lift-scored evidence books. On **Sealed Exam v4 (2026-11-22, 30 lives + 10 shuffle lives)**, `Dami v2 max` and `Dami v2 learn` passed **10/10 criteria** and **27/27 three-layer checks** (pass line, beating all 7 simple baselines, and collapsing on the shuffle control), while all 7 baselines passed **0/10**. Yet outside its hand-designed reading flags (e.g., an unseen swap verb), accuracy collapsed to `0.022`.
2. **Edition 3 (Dami v3, Findings 245–409, formally archived 2026-12-10)** replaced task-specific flags with a nested multi-coordinate scene-graph foundation, **15 formal definitions and 7 machine-checked axioms** (including object conservation `A4` and left-right mirror symmetry `A7`), a **234-rule harvested schema library**, and wake-sleep program synthesis with an update-gate ratchet and method-layer branching. Without being given word meanings, `Dami v3` passed **10/10 criteria** on Sealed Exam v4 (`24/27` three-layer checks; the 3 non-collapsing shuffle lines stemmed transparently from unshuffled scene-physics axioms), achieved **3× faster transfer** on unseen lives via wake-sleep library growth, and re-synthesized 11 withheld physical laws + gravity from scratch to recover **10/10** with zero degraded lines. Across **44 procedural Grade-1 curriculum worlds**, Dami v3 reached near-`1.000` on arithmetic, place value, equations, 3D shape rolling/stacking, clocks, measurement, 3-SAT puzzles, and noisy testimony trust (`0.990`). However, reaching that breadth accumulated **96 switches (84 active)** and **85 documented human-share design entries (`G1–G85`)**, demonstrating an architectural ceiling of discrete symbolic exact-match search. Edition 3 was therefore paused and archived cleanly at commit `9737f84` (Findings 1–409).
3. **Edition 4 (Dami v4 / Helix v6.0 Base Locked, 10 `ACTIVE_CORE` DNAs, `coord-space-ai`, tag `v6.0-locked`)** distills the validated principles of Editions 1–3 (`Origin 'Self'`, memory-first invariance, firewall/ratchet governance, sleep consolidation, 0% Attention) into a continuous differentiable **wave-physics and local constraint-propagation neural architecture** (`~70K–300K` parameters, `0%` Attention, `0%` Softmax, `0%` string rules, `0.000e+00` firewall gradient leak), governed by a **45-card Dormant DNA Vault** (`10 ACTIVE_CORE · 31 DORMANT · 1 INCUBATING · 3 RETIRED`) with Stage-1 human approval and mandatory `shuffle(y)` permutation null controls. Across **3 independent seeds (`42, 137, 2026`)**, Helix v6.0 achieves **`3/3` paired wins** and **100% null-control pass** across **all 8 unified pillars**:
   - **Visual, 2D Logic & Continual Learning (v5.5, 4 pillars)**: `Task S` OOD `61.5 ± 2.8%` (`+5.4%p`, Mid-Model Swap `0ep` `9.6% → 34.3%`); `12×12 → 24×24` 4× zero-shot multi-hop logic **`80.2 ± 2.3%`** (`1.79×` latency) vs Transformer `63.2 ± 3.2%` (`7.06×` latency, **`3.95×`** scaling gain); `64×64` (`7.1×`) resolution extrapolation **`66.1 ± 3.6%`** vs fixed-pixel `14.1%`; 4-stage continual learning past-3 average **`62.7 ± 2.1%`** vs `NoCLS 0.0%` (`100.0%` hologram recall).
   - **Shader Early-Z/DoF Text Propagation (`+134` params)**: `Task A` Clean **`99.7 ± 0.4%`**, +3 unseen distractors **`96.1 ± 2.7%`**, +6 unseen distractors **`91.8 ± 5.9%`** (`AVG 95.9 ± 3.0%` vs `M1 74.8 ± 10.8%` and Transformer `32.3 ± 2.6%`), with spontaneous Early-Z background culling rising `54.4% → 64.9% → 72.1%`.
   - **Prim Expanding Island + Radar CFAR (`+2` params)**: trained only on `1–2` hops, extrapolating to `10–12` hops (`6×` length) at **`95.3 ± 2.1%`** and 3-distractor storm at **`96.4 ± 0.7%`** (`5-arena AVG 97.6 ± 0.6%` vs fixed-threshold `63.2 ± 21.4%`, eliminating `Seed 137` collapse `33.0% → 96.9%` and slashing variance `37.5×`).
   - **Origin `'Self'` Bat Sonar Pre-Router & OOD Radar**: routes `ShaderG2Text` vs `Prim-CFAR` across 7 mixed arenas at **`97.7 ± 0.2%`** using only **`1.03×`** compute (vs `Dual 2.00× = 88.2 ± 1.0%`, **`-48.5%`** compute and **`+9.5%p`** accuracy), blocks OOD/cancelled/cross-scope hallucinations at **`100.0 ± 0.0%`** (`AUROC = 1.0000`), detects contradictions at `100.0%`, and saves `82.4%` sleep compute via Doppler shift selection.
   - **Acoustic-Wave v5.6 + Hybrid Chronobreak Long-Term Memory**: **`100.0 ± 0.0%`** on zero-backprop (`0-BP`) **200-, 500-, and 1,000-turn** streams (`960` chatter turns, `96.02%` masked at `0 bits`, ANC update `100.0%` vs `No-ANC 5.8%`) in **`5,280 B (5.16 KB)`** — **`1,372.3×`** smaller than Transformer KV-cache (`6.91 MB`, `12.8 ± 1.7%`) — and **`100.0%`** across all 5 hybrid extreme-stress attacks (including 1,000-tick time-travel Chronobreak and 50% patch drift).

We report both breakthroughs and honest falsifications (including neural Euler-degree failure, high-epoch multi-hop overfitting, Post-Processing ECE trade-offs, and current synthetic small-scale bounds), and establish a dual-layer memory compatibility schema (`helix-mem-6.0`) so long-term memory remains lossless across future model upgrades.

---

## 1. Lineage Overview: Four Editions in One Table

The research began with three independent learners on a shared sealed exam (**Helix Gold / Dami**, **Helix Teal / Ara**, **Helix Blue / Sia**). After sealed exams v1 and v2, sibling sessions **Helix Blue** (`sia-conv-v27`, fixed for v3) and **Helix Teal** (`s1+win2+me`, fixed for v3) were paused by author decision on **2026-11-11** to concentrate effort on the **Helix Gold / Dami** lineage. Table 1 summarizes all four editions of that lineage.

| Edition | Working Period | Primary Repository / Ref | Core Representation | Sealed Exam / Benchmark Result | Key Lesson / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Edition 1**<br>*(Helix Gold v1 / 다미 1판)* | 2026-09 → 2026-11-13 | `paper-human-learning-lineages` (`v1.0–v1.1`, Findings 1–213) | Module A fixed codes + bag-of-moments GRA + method layer | Own world `0.90–1.00`, RSI `+0.050`; **Sealed v1 / v2 / v3: `0/10`** | Bag-of-moments & frame-over-scene non-transfer diagnosed (**Paper 1.0**) |
| **Edition 2**<br>*(다미 2판)* | 2026-11-15 → 2026-11-18 | `recursive-improvement-experiment` (`dami2/`, Findings 214–244) | Shape+instance+position + ordered phonological reading + lift books (37 flags) | **Sealed v4: `max 10/10 (27/27)`, `learn 10/10 (27/27)`, `alone 3/10`** | Solved sealed v4, but `0.022` outside hand-built flags (Finding 238) |
| **Edition 3**<br>*(다미 3판)* | 2026-11-18 → 2026-12-10 | `recursive-improvement-experiment @ wf2nkg` (`9737f84`, Findings 245–409) | Nested 6-space scene graph + 15 defs / 7 axioms + 234-rule schema library + Wake-Sleep | **Sealed v4: `10/10 (24/27)` (0 word meanings given)**; 44 Grade-1 worlds ~`1.000`; 11 laws re-synthesized | Symbolic switch proliferation (`96` switches, `85` human-share entries); **Archived 2026-12-10** |
| **Edition 4**<br>*(다미 4판 / Helix v6.0)* | 2026-12-01 → 2026-12-10 | `coord-space-ai` (Tag `v6.0-locked` / `0da560c`) | **0% Attention · 0% Softmax** differentiable wave-physics + 10 `ACTIVE_CORE` DNAs (`DNA Vault 45`) | **8 unified pillars, 3-Seed `3/3` wins, 100% `shuffle(y)` pass** (`97.7%@1.03×`, `100%` 1,000t 0-BP, `1,372×` comp.) | **Base Architecture Locked (2026-12-10)** with `helix-mem-6.0` compatibility contract |

---

## 2. Sealed Exam v3 & Edition 2 (Dami v2): Breaking the Non-Transfer Wall

### 2.1 Sealed Exam v3 (2026-11-12) and Diagnosis
Following Savepoint v2 (`2026-11-05`), **Sealed Exam v3** (`gen-v3`, 30 lives + 10 shuffle lives, `manifest sha256 c4bbf76ee855`, `seed_sha256 f7a5d4191655`) was opened on 2026-11-12 for Helix Gold alone (keys remain sealed under `Q67 (a)` in case sibling sessions resume). Edition 1 (`whole` and `alone`) again passed **`0/10` criteria** (Finding 211): element memory reached only `0.281 / 0.269`, `C1 where 0.022 / 0.121`, and multi-moment tracking `C8 0.014–0.082`. Together with Findings 211–213, this confirmed that patching Edition 1's converter could not overcome its bag-of-moments foundation, motivating a ground-up redesign (`Q74`).

### 2.2 Edition 2 Redesign (`dami2/`, Findings 214–244)
Edition 2 rebuilt perception, memory, and readout around four structural changes (`DAMI2_DESIGN.md`, `DAMI2_COMPARE.md`):
1. **Object identity decomposition**: separating *shape (kind)*, *instance ID*, and *grid position* so learned names and properties transfer to unseen instances of the same kind.
2. **Ordered & phonological input**: reading sentences sequentially with Korean Hangul syllable decomposition (onset/nucleus/coda), enabling zero-shot particle selection by coda phonology (`S2`, Finding 216: `0.994` with sound vs `0.497` without).
3. **Separated evidence books & lift scoring**: replacing one pooled co-occurrence table with role-separated books scored by *lift above baseline frequency*, preventing high-frequency sentence frames from outvoting visual scenes (`S1`, Finding 214: naming `0.031 → 1.000`, shuffle `0.078`; `@nwf` frame penalty `-0.17 → 0.00`, Finding 215).
4. **Incremental curriculum tracks (`S1–S4d`, `T1–T4`, `BodyT1d`)**: expanding to Korean clauses/negation/honorifics (`T1`), arithmetic up to 99 (`T2`), desires/emotions/false belief/time (`T3`), and speech/turn-taking (`T4`).

### 2.3 Sealed Exam v4 Results (2026-11-22)
**Sealed Exam v4** (`gen-v3`, `manifest 075ec021ce23`, `seed_sha256 16208c1b8923`, keys sealed under `Q67 (a)`) was answered using code frozen before opening (`commit 1a979665f8bc`, fingerprint `320185d52063`, `PYTHONHASHSEED=0`, answers committed prior to grading in `exam_answers/v4_*`). Table 2 reports the exact graded results (`shared-curriculum/exam/v4/RESULTS.md`, Finding 275):

| Learner / Baseline | Criteria Passed | 3-Layer Checks | C0 Mem | C1 Who/What/Where | C2 Fast-Map | C3 Count | C4 Add/Sub | C5 Cross-Lang | C6 Physics (Perm) | C7–C8 Track | C9 Spatial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dami v2 max`** *(all P flags)* | **`10/10`** | **`27/27`** | `1.000` | `1.000 / 0.993 / 1.000` | `0.967` | `1.000 / 1.000` | `1.000 / 1.000` | `0.994` | `1.000` (`1.000`) | `1.000` | `1.000` |
| **`Dami v2 learn`** *(max + S flags)* | **`10/10`** | **`27/27`** | `1.000` | `1.000 / 0.993 / 1.000` | `0.967` | `0.993 / 0.995` | `1.000 / 1.000` | `0.994` | `1.000` (`0.989`) | `1.000` | `1.000` |
| `Dami v2 alone` *(body only)* | `3/10` | `14/27` | `1.000` | `1.000 / 1.000 / 0.841` | `0.017` | `0.107 / 0.303` | `0.087 / 0.572` | `0.960` | `1.000` (`0.839`) | `0.984–1.000` | `0.398` |
| **`Dami v3`** *(0 word meanings given)* | **`10/10`** | **`24/27`**\* | `1.000` | `1.000 / 1.000 / 1.000` | `0.717` | `0.998 / 1.000` | `0.997 / 1.000` | `0.999` | `1.000` (`0.994`) | `1.000` | `1.000` |
| 7 Simple Baselines (`M,C,N,B,L,T,S`) | `0/10` | — | `≤0.890` | `≤0.569 / ≤0.260 / ≤0.287` | `≤0.400` | `≤0.104` | `≤0.572` | `≤0.333` | `≤0.461` | `≤0.054` | `≤0.389` |

*\*Honest shuffle-control note on `Dami v3` (`24/27` vs `27/27`)*: On `v4_shuffle` (10 lives), `Dami v3` collapsed cleanly below pass line on 24 of 27 judged lines, but remained high on `C4 box emptied pair (0.938)` and `C6 contact prediction/pair (1.000)` because its built-in visual scene-physics axioms judge physically impossible scenes directly from unshuffled visual transitions regardless of shuffled text.

**Edition 2's Honest Limit**: Although Edition 2 cleared `v4` at `10/10`, Finding 238 demonstrated that an unseen swap verb outside its fixed physics list (`"바꾸다"`) scored only `0.022`, and every new domain added human-engineered flags (`H21–H39`). This motivated **Edition 3**.

---

## 3. Edition 3 (Dami v3): General Symbolic Thinking Logic & Formal Archival Record

Because Edition 3 research was formally concluded on **2026-12-10** (after ~900 commits and 409 numbered findings in `recursive-improvement-experiment @ claude/github-code-file-check-wf2nkg`, final commit `9737f84`), we record its complete architecture, empirical achievements, and the exact scientific reason it was superseded by Edition 4.

### 3.1 Architecture: Multi-Coordinate Scene Graph, Formal Axioms, and Wake-Sleep Program Library
Edition 3 (`GENERAL_LOGIC_BRIEF.md`, `DAMI3_DEFINITIONS.md`, `RULE_HARVEST.md`) replaced Edition 2's 37 domain flags with three layers:
1. **Fixed Mathematical Foundation (`바탕`)**:
   - **Six Coordinate Spaces in a Nested Scene Graph**: 2D body grid `(x, y)`, 1D time line, 1D number line, discrete property axis (color/shape), per-agent perspective layer (for beliefs/desires), and 1D word line — where each entity carries a local frame composed with its parent frame (`parent × local`, inspired by game-engine scene graphs), and relations (`above`, `beside`, `inside`) are computed from coordinates rather than memorized.
   - **15 Formal Definitions & 7 Machine-Checked Axioms (`DAMI3_DEFINITIONS.md`, Findings 269–273)**: Inspired by Lean's type kernel ("a Lean whose verifier is physical observation"), every candidate scene interpretation is machine-checked against invariants `A1` (unique location), `A2` (at most one object per cell), `A3` (in-bounds), `A4` (**object conservation**, cutting median steps to 0.9 accuracy on `50×50 U1` from `75 → 30` with `revise` belief updating), `A5` (kind invariance), `A6` (translation), and `A7` (**left-right mirror symmetry**, lifting unseen-direction pushing from `0.000 → 1.000`).
   - **Origin `'Self'` & Two-Sides Principle (`D139`)**: Distinguishing *self-generated* vs *external* evidence so the learner counts only external observations during learning, preventing self-reinforcing model collapse.
2. **Schema Program Library (`RULE_HARVEST.md`: 234 harvested rules)**: Compositional primitive operations (math `69`, mechanics `122`, physics `17`, convention `12`, play `7`, mind `7`) supplied *without* word-to-operation mappings — the body discovers which words bind to which program compositions by matching before/after scene transitions (`explain`).
3. **Wake-Sleep Program Synthesis, Ratchet Gate & Method-Layer Branching (`DAMI3_LOOP_MAP.md`)**:
   - **Wake**: Searches short compositions covering observed scene differences and counts word-program co-occurrences.
   - **Sleep + Update-Gate Ratchet (`G6–G7`)**: Compresses frequent sub-programs into new schemas and accepts a modified library copy only when it explains `≥ 5` additional held-out moments with **`0` regressions** (`swap` + `rivals=2` + `same_word`).
   - **Method-Layer Branching (`method`, Findings 322–323)**: Transferred Edition 1's held-out `1/4` trial branching into Edition 3's sleep loop, adjusting the evidence threshold `N ∈ [2, 8]` online (`9` learning-curve advances vs `3` delays, `0` degraded lines across 94 lives).

### 3.2 Key Verified Achievements of Edition 3 (Findings 245–409)
- **Sealed Exam v4 (`10/10`, 2026-11-22)**: Passed all 10 criteria without being given word meanings (Table 2).
- **Recursive Learning Acceleration (`G6b`, Finding 257)**: Growing the schema library during a first unseen life accelerated learning on a subsequent unseen life by **`3×`**.
- **Self-Synthesis of Withheld Physics (`S2T / default.py`, Findings 277–299)**: With 11 hand-given physical laws and gravity (`push`, `put-in`, `take-out`, `pour`, `falling`) removed from the body, `Dami v3` re-synthesized valid executable programs (`each_inside(x0, drop_beside)`, `push`, `falling`) across two development lives (`dev1002`, `dev1003`) and achieved **`10/10`** on both unseen `dev1005` and Sealed Exam `v4` with **`0` degraded lines** (`8/8` byte-exact regression).
- **Speed Optimization (`EXPLAIN_CACHE`, Finding 279)**: Eliminated redundant scene copying and explanation searches, cutting wall-clock time **`7.2×`** (`137.1s → 19.1s` per life) with byte-identical answers.
- **Broad Elementary Grade-1 Curriculum Coverage (`GRADE1_YARDSTICK.md`, 44 procedural worlds `world_*.py`, Findings 300–409, Savepoint `2026-12-10`)**:
  - **Number & Arithmetic**: Counting `1–99`, ordinals forward/backward (`back=3`, `attrs=5`: `0.993–1.000`), place-value bundles (`units`: `0.008 → 1.000`), decomposition/composition (`word_ops`, `scope`: `1.000`), 2-digit & 3-number equations with unknown `□` (`eq_chain`: `0.007 → 1.000`), inverse undoing (`undo`: `0.995`), missing-step filling (`fill`: `0.990–1.000`), container comparison (`compare=4`: `0.983–1.000`), and unseen number-order frame operations (`frame_ops=2`, `T2X2` on unheard `61–97`: **`1.000`**, Findings 408–409).
  - **Geometry, Measurement & Time**: 3D shape physics — spheres roll & don't stack, boxes slide & stack, cylinders roll horizontally and stack vertically (`looks=3`, `T2O`: `0.98–1.000`); spatial left/right/floor (`sides`, `attrs=5`: `1.000`); length (`measure`), balance scale (`weigh`), Cavalieri slice area (`area`), cup hollow volume (`hold`: `1.000`, Finding 406–407); analog clock reading with contrast-by-omission (`hands=2`, `contrast=2`: `0.510 → 1.000`, Findings 404–405); weekday & month cycles (`T2W/T2W2`: `1.000`).
  - **Logic, Epistemology & Memory**: 3-SAT unit-propagation condition puzzles (`puzzle`, Finding 359), memory reconsolidation with cancellation markers (`reconsolidate`, Finding 352), sequence periodicity + trend (`cycles`, `lift_lag=2`), and **noisy testimony with per-speaker trust learning (`trust`, Findings 363–364)**: learning speaker reliability from verified outcomes achieved **`0.990`** under contradictions and **`0.912`** under soft-clause strength aggregation.

### 3.3 Honest Diagnosis: Why Edition 3 Was Suspended (2026-12-10)
Despite its impressive breadth across 44 discrete symbolic worlds, Edition 3 revealed two structural ceilings that prevented it from serving as a scalable general foundation:
1. **Switch and Human-Share Proliferation**: By Savepoint `2026-12-10` (`SWITCHES.md`, `HUMAN_SHARE.md`), the body had accumulated **96 switches (84 active in `default.py`)**, **85 documented human-share design items (`G1–G85`)**, and **234 hand-harvested rules**. Even when unified into five "reading-choice atoms" (`Q107`), nearly every newly added domain still required a human-designed reading book or switch.
2. **Discrete Exact-Match Symbolic Ceiling**: Symbolic exact-match search (`explain`) requires clean discrete object-slot states on small grids (`5×5`) and explicit `world_*.py` scene transitions; it cannot natively ingest continuous noisy visual grids (`24×24 → 64×64`), continuous Korean phonology/semantics, or long noisy multi-distractor text streams without combinatorial search explosion.

Rather than continuing to add switches toward `100+`, the author cleanly archived Edition 3 at `Savepoint 2026-12-10` (`commit 9737f84`, Findings 1–409, with full byte-exact SHA-256 checkpoints `savepoints/2026-12-10/`) and transferred its core architectural invariants into a continuous differentiable **0% Attention** wave-physics substrate: **Edition 4 (Helix v6.0)**.

---

## 4. Edition 4 (Dami v4 / Helix v6.0 Base Locked): 0% Attention Wave-Physics Architecture

Developed in `isolesta-hue/coord-space-ai` (`2026-12-01 → 2026-12-10`, officially locked at commit `0da560c`, release tag `v6.0-locked`), **Helix v6.0** asks whether a small (`~70K–300K` parameter) end-to-end differentiable neural architecture using **0% Attention**, **0% Softmax core**, **0% string rules**, and **zero global backpropagation across block firewalls (`0.000e+00`)** can unify visual perception, occlusion repair, multi-hop reasoning, ultra-long 0-BP streaming memory, and zero-hallucination abstention.

### 4.1 The Dormant DNA Vault Governance System (45 Cards, 10 `ACTIVE_CORE`)
To eliminate Edition 3's switch bloat, every mechanism in Edition 4 is managed inside a JSON-persisted **Dormant DNA Vault** (`vault_registry.json`, 45 total cards: **`10 ACTIVE_CORE · 31 DORMANT · 1 INCUBATING · 3 RETIRED`**) with four hard safeguards (`verify_step1_dna_vault.py`, 7/7 checks):
1. **Zero-Pollution Sandbox (`ShadowSlotContext`)**: Every candidate mechanism attaches to a shadow copy of the core model (`champion L1 delta = 0.0`).
2. **Mandatory Forensic & Null Controls (`E1`)**: Every experiment checks runtime `0% Attention`, firewall gradient norm `0.000e+00`, weight movement, and a **`shuffle(y)` permutation null control** (training with shuffled labels must collapse to chance).
3. **Strict Occam Ratchet (`E2`, D169)** & **Stage-1 Human Approval Ladder**: Unverified mechanisms cannot be promoted to `ACTIVE_CORE` (`PermissionError`); marginal or scale-specific mechanisms are frozen in `DORMANT` with automatic `ScaleTrigger` recall conditions; falsified mechanisms are permanently logged in `RETIRED` as failure vaccines.

### 4.2 The 10 Official `ACTIVE_CORE` DNAs of Helix v6.0

| # | DNA ID | Edition | Slot | Core Mathematical / Physical Principle |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`T1-E_ood_local_deq`** | `v5.5` | `feedback_rule` | Dual stop-gradient firewalls (`0.0`) + `1-Step DEQ` equilibrium differentiation + OOD-invariant local teacher signal (`-58.8%` VRAM, `1.82×` faster) |
| 2 | **`T3-B3_dev_invariant_rewiring_v8`** | `v5.5` | `slow_plasticity` | Ultra-slow developmental rewiring of low-contribution units under a `60%` capacity floor invariant (`+0` extra params/VRAM) |
| 3 | **`G1_wave_dirichlet_memory`** | `v5.5` | `memory_geometry` | **Dual Law of Wave Memory** (inspired by Riemann-Zeta / Fourier superposition): full complex wave $W$ + `Self` pilot auto-freeze for episodic recall (`97–100%`), magnitude spectrum terrain $\|W\|$ + interferometric background cancellation + `Top-64` 4-bit integer snapshots (`16 KB`) + `Wake-on-Need` for continual learning |
| 4 | **`G2_minesweeper_constraint_prop`** | `v5.5` | `memory_geometry` | `0% Attention` $O(N)$ shared 3×3 8-neighbor local belief-propagation field (`1-Step DEQ`), sharing 100% of weights between visual occlusion repair and 2D multi-hop grid logic |
| 5 | **`E1_forensic_shuffle_control`** | `v5.5` | `eval_harness` | Runtime structural firewall proof + `shuffle(y)` permutation null control |
| 6 | **`E2_d169_occam_ratchet_strict`** | `v5.5` | `eval_harness` | Occam complexity tax + Stage-1 human-approval governance ladder |
| 7 | **`G2_shader_earlyz_dof_text`** | **`v6.0`** | `memory_geometry` | **GPU Graphics Shader Pipeline (`+134` params)**: Shadow-Wall Raymarched Bloom (learned sentence-boundary opacity wall) + differentiable 1-hop partner CDMA echo + Early-Z Depth Buffer $z_t$ & Depth-of-Field (DoF) aperture $w_{\text{dof}}$ |
| 8 | **`M2_prim_island_cfar_multihop`** | **`v6.0`** | `memory_geometry` | **Prim Expanding Island + Radar CFAR (`+2` params)**: minimum-area island expansion (`+0.15·area`) + bistable sigmoid CDMA repeater + real-time Constant False Alarm Rate adaptive threshold $\theta_{\text{cfar}} = \theta_0 + k_1 \sigma_{\text{clutter}} + k_2 \mu_{\text{bg}}$ |
| 9 | **`R1_bat_sonar_prerouter_ood_radar`** | **`v6.0`** | `boundary_gate` | **Origin `'Self'` Bat Sonar**: CFAR signal-to-clutter (SCR) OOD/cancellation abstention (`ABSTAIN_MISSING`), contradiction detection (`ABSTAIN_CONFLICT`), Doppler phase-shift selective sleep (`82.4%` savings), and `~12K` 1-ping Pre-Router (`2.00× → 1.03×` compute) |
| 10 | **`G1_acoustic_wave_hybrid_v60`** | **`v6.0`** | `memory_geometry` | **Acoustic-Wave v5.6 + Hybrid Chronobreak**: continuous phase scope $k_s = e^{i\theta}$ + non-saturating `softplus` MP3 psychoacoustic masking (`96.02%` chatter at `0 bits`) + ANC 180° antiphase cancellation (`-α W_old + W_new`) + Shazam $O(1)$ `route_key=k_ent` + 2-layer I-Frame wave / P-Frame deterministic replay time-cell memory |

---

## 5. Official 3-Seed (`42, 137, 2026`) Verification Across All 8 Pillars

All Edition 4 benchmarks were evaluated across **3 independent random seeds (`42, 137, 2026`)** on NVIDIA Tesla T4 GPUs with identical data splits, paired baselines, and mandatory `shuffle(y)` permutation null controls.

### 5.1 Visual, 2D Logic & Continual Learning (v5.5 Pillars 5–8)

![Helix v5.5 3-Seed Statistical Lock Dashboard](figures/fig1_helix_v55_3seed.png)

| Pillar (3-Seed `Mean ± Std`) | Baseline | **`Helix v5.5 / v6.0`** | Gain / Paired Wins | Forensic & Null Control |
| :--- | :---: | :---: | :---: | :---: |
| **Pillar 5: `Task S` OOD Perception** | `v4 Champ` `56.1 ± 3.1%` | **`61.5 ± 2.8%`** | `+5.4%p` (`3/3`) | Firewall `0.0`, `null 11.5% OK` |
| — Unseen Invariance / 20% Occlusion | `48.2%` / `42.6%` | **`59.3%` / `49.1%`** | `+11.1%p` / `+6.5%p` (`3/3`) | Static wake rate `3.3 ± 1.5%` |
| — Mid-Model Swap (`0ep → 3ep` Recovery) | `9.6 ± 0.9% → 56.5 ± 2.0%` | **`34.3 ± 9.1% → 65.2 ± 2.7%`** | `+24.6%p` / `+8.7%p` (`3/3`) | `24×24` hologram `97.9 ± 1.8%` |
| **Pillar 6: `12×12 → 24×24` 4× Zero-Shot Logic** | `Transformer` `63.2 ± 3.2%` (`7.06×` lat.) | **`80.2 ± 2.3%`** (`1.79×` lat.) | **`+17.0%p` (`3/3`, `3.95×` scale)** | `0% Attn`, `null 49.4% OK` |
| **Pillar 7: Coupled `Task SM` `24×24` Joint HM** | `NoCLS 0.0%` / `NoG2+CLS 44.5 ± 2.3%` | **`50.9 ± 2.8%`** *(chance 6.25%)* | `+6.4%p` / `+50.9%p` (`3/3`) | Hologram `96.9 ± 1.1%` |
| **Pillar 8: `64×64` (`7.1×`) Resolution Extrapolation** | `Fixed Pixel` `14.1 ± 0.8%` | **`66.1 ± 3.6%`** | **`+52.1%p` (`3/3`)** | Pure continuous interpolation |
| **Pillar 8: 4-Stage Continual (`A→B→C→D`)** | `NoCLS` past-3 `0.0 ± 0.0%` | **Past-3 `62.7 ± 2.1%` / All `63.7 ± 2.4%`** | **Forgetting `4.8×` cut (`3/3`)** | **Hologram `100.0 ± 0.0%` (`96/96`)** |

### 5.2 Korean Multi-Hop, Shader Storms, Bat Sonar & 1,000-Turn 0-BP Streaming (v6.0 Pillars 1–4)

![Helix v6.0 Official 3-Seed Final Verification Dashboard](figures/fig4_helix_v60_3seed.png)

| Pillar (3-Seed `Mean ± Std`, `All Nulls = PASS`) | Model | Key Metrics | Paired Wins | Key Architectural Finding |
| :--- | :--- | :--- | :---: | :--- |
| **Pillar 1: `Task A` Clean + 3D/6D Zero-Shot Distractor Storms** (`50ep`) | `SmallTransformer_Attn` (`152.5K`) | Clean `56.3 ± 5.2%` · 3D `21.0 ± 0.6%` · 6D `19.6 ± 2.5%` (AVG `32.3%`) | — | Collapses under unseen distractors |
| | `M1_G2Text_CDMA` (`106.6K`) | Clean `97.7 ± 2.2%` · 3D `67.9 ± 13.3%` · 6D `58.8 ± 16.9%` (AVG `74.8%`) | `3/3` vs TF | `g_pool` dilution under 3–6 distractors |
| | **`ShaderG2Text_EarlyZ_DoF` (`106.7K`, `+134p`)** | **Clean `99.7 ± 0.4%` · 3D `96.1 ± 2.7%` · 6D `91.8 ± 5.9%` (AVG `95.9 ± 3.0%`)** | **`3/3` vs M1** | **`+21.1%p`, variance `3.7×` smaller; Early-Z culls `54.4%→64.9%→72.1%`** |
| **Pillar 2: `Task R` Multi-Hop Extrapolation (`1–2h` trained → `10–12h` `6×` ZS + 3D Storm)** (`50ep`) | `SmallTransformer_Attn` | `1–2h 47.2%` · `4–5h 35.6%` · `3D 18.7%` · `6–8h 31.8%` · `10–12h 26.3%` (AVG `31.9%`) | — | Fails length extrapolation |
| | `M2_PrimIsland_Fixed` (`68,699`) | `1–2h 80.9%` · `4–5h 70.8%` · `3D 48.7%` · `6–8h 66.1%` · `10–12h 49.4%` (AVG `63.2 ± 21.4%`) | — | Collapses on `Seed 137` (`33.0%`) |
| | **`M2_PrimIsland_CFAR` (`68,701`, `+2p`)** | **`1–2h 99.6%` · `4–5h 98.8%` · `3D 96.4%` · `6–8h 98.0%` · `10–12h 95.3 ± 2.1%` (AVG `97.6 ± 0.6%`)** | **`3/3` vs Fixed & TF** | **`+2` params eliminate seed collapse (`37.5×` variance drop!)** |
| **Pillar 3: 7-Arena Unified Routing** (`ShaderG2Text` + `Prim-CFAR`) | `SW_Dual_Confidence` (`2.00×`) | 7-Arena AVG `88.2 ± 1.0%` (`2.00×` compute) | — | Runs both specialists on every input |
| | **`BatSonar_PreRouter` (`1.03×`)** | **7-Arena AVG `97.7 ± 0.2%` (`1.03 ± 0.00×` compute)** | **`3/3`** | **`-48.5%` compute AND `+9.5%p` higher accuracy!** |
| | `BatSonar_Cascade` (`1.04×`) | 7-Arena AVG `97.6 ± 0.3%` (`1.04 ± 0.00×` compute) | `3/3` | Calls 2nd expert only on low margin |
| **Pillar 4: `Task E` + `200t/500t/1,000t` 0-BP Streaming + OOD Sonar + Hybrid 5-Extreme** (`55ep`) | `SmallTransformer_Attn` | Task E `22.6%` · `1,000t 12.8 ± 1.7%` (`7,245,824 B = 6.91 MB`) | — | $O(T^2)$ KV-cache explosion |
| | `Helix_NoANC` *(ablation)* | Task E `75.8%` · `1,000t 63.1 ± 2.8%` (`rule_update 5.8 ± 1.2%`) | — | Fails fact updates without ANC |
| | **`Helix_v56_AcousticWave` (`78.9K`)** | **Task E `99.9 ± 0.2%` · `200t/500t/1,000t` ALL `100.0 ± 0.0%` · `rule_update 100.0%`** | **`3/3` vs TF & NoANC** | **`5,280 B (5.16 KB)` = `1,372.3×` compression, `96.02%` chatter masked, `0 B` growth `500t→1,000t`** |
| | **`OriginSelfBatSonar` & `Hybrid`** | **Known `100.0%` · OOD Block `100.0%` (`AUROC 1.000`) · Hybrid 5-Extreme `100.0%`** | **`3/3`** | `14.4 KB` / `18.5 KB` (`1,000`-tick Chronobreak, `50%` patch drift) |

### 5.3 Supporting Local Proof Dashboards (Phase 9A & Phase 9B)
- **Phase 9A (`fig2_phase9a_bat_sonar.png`)**: Local OOD/missing/cancelled/cross-scope abstention `24/24 (100.0%)` vs standard argmax `0/24 (0.0%)`, contradiction detection `6/6 (100.0%)`, Doppler selective sleep `17.6%` hot buckets (`82.4%` compute saved).
- **Phase 9B (`fig3_phase9b_shader.png`)**: Local GPU-graphics proofs `4/4 ALL PASS` — Vertex Shader 3-View Camera Projection (`100.0%`, `18/18` from one `2 KB` complex wave field), 0-BP Skinning Bone Swap (`100.0%`, `18/18` across all 3 views), UV Re-skinning 9-Hop Zero-Shot Analogical Transfer (`100.0%`, `30/30` unseen novel-word skins), and Early-Z 90% background culling (**`10.11×` speedup**, `1148.95ms → 113.66ms`, exact match `True`).

![Helix Phase 9A Bat Sonar Radar Dashboard](figures/fig2_phase9a_bat_sonar.png)
![Helix Phase 9B Shader Pipeline Dashboard](figures/fig3_phase9b_shader.png)

---

## 6. Long-Term Memory Compatibility Contract (`helix-mem-6.0`)

A recurring practical question when evolving an experimental architecture is how to lock long-term memory so that future architectural upgrades (`v6.1+`, `v7.0`) do not invalidate previously accumulated memories. Helix v6.0 solves this at the data-contract level with two layers:

1. **Layer 1 — Frozen-Carrier Fast Wave Bank (`I-Frame`, `helix-mem-6.0`)**: All complex wave packets (`G1-Wave`, `AcousticWave`) bind against the deterministic carrier specification `JamoPhaseWaveEncoder(wave_dim=256, max_syllables=6, seed=42)` and SHA-256 unit-circle keys. Any future neural inference upgrade (`v6.1+`) preserving this carrier seed reads existing v6.0 wave banks with **`0%` migration loss**.
2. **Layer 2 — Architecture-Independent Deterministic Event Log (`P-Frame`)**: `HybridChronobreakMemory` concurrently stores ultra-compact canonical event tuples `(tick, op, scope, entity, value)` (`~1.2 KB` per 1,000 turns). Even if a future `v7.0` completely changes `wave_dim` or replaces the neural substrate, deterministic replay re-projects the entire lifetime memory into the new representation space with **`100%` lossless fidelity**.

---

## 7. Scientific Honesty: Falsifications, Trade-Offs, and Scope Limits

Consistent with Paper 1.0's commitment to reporting failures alongside gains, we explicitly record what did **not** work or carries clear trade-offs:

1. **Edition 3 Switch & Symbolic Ceiling**: Reaching Grade-1 breadth in Edition 3 required `96` switches and `85` human-share entries on discrete `5×5` grids, motivating archival rather than indefinite patching (§3.3).
2. **Neural Euler-Degree Falsification (`D_euler_degree_symbolic_replay`)**: In Phase 7, adding Euler vertex-degree parity directly inside a neural propagator degraded `4–5` hop zero-shot accuracy (`M3_EulerDegree 22.8%`, `C1_PrimEuler 45.8%`) compared to pure `PrimIsland` (`96.0%`); archived in `DORMANT` strictly for symbolic P-Frame graph checks.
3. **High-Epoch Multi-Hop Over-Specialization (Phase 8)**: Training `Task R` for `75` epochs over-specialized to `1–2` hops and dropped `4–5` hop extrapolation (`96.0% → 82.5%`); optimal operating point was verified and locked at `50ep` (`Task A 50ep · Task R 50ep · Task E 55ep`).
4. **Post-Processing Calibration Trade-Off & Warm-Process AOT Timing (Phase 9B)**: Fitting a single Post-Processing temperature scalar (`T = 1.56`) on a mixed `Clean + 2D` calibration set cut `3D-Storm` ECE from `0.038 → 0.021` (vs `M1 0.217`, `TF 0.709`), but nudged `Clean` ECE slightly (`0.002 → 0.009`), so it is retained as an opt-in module (`use_postproc_calib`). AOT stutter measurement inside an already-warm post-training GPU process measured `1.00–1.03×` (`Cold 1st ≈ Warm p99`); cold-compilation benefits apply only to freshly started inference processes.
5. **Retired Failure Vaccines (`RETIRED: 3`)**: Unverified autonomous self-modification (`P0`: utility `-0.192`, `98%` cheat acceptance), phase-stripped `B=1` terrain-only holograms (`0.0%` individual memory separation), and 2-axis-only Nonogram projections (switching ambiguity).
6. **Current Scale and Benchmark Bounds**: All Edition 4 results are established on compact (`70K–300K` parameter) models over controlled synthetic visual, 2D-logic, and Korean relational/streaming benchmarks. Transfer to open-vocabulary natural corpora and high-resolution real-world vision remains future work (`v6.1+`), where the Dormant DNA Vault's scale-triggered cards (`D_bvh_spatial_index`, `D_fastcdc_episodic_chunk`, `D_hub_ratio_evo_d14`, `D_rag_hierarchical_gate`, `T2-D`) are pre-registered for automatic recall.

---

## 8. Code, Data, and Reproducibility Across Repositories

- **Public Release Repository (`isolesta-hue/paper-human-learning-lineages`, Version 2.0)**:
  - `paper1/`: Archived Paper 1.0 (Zenodo DOI `10.5281/zenodo.23585254`), Savepoint v2, sealed exams `v1` and `v2` with keys, and Edition 1 code (`helix_gold/`).
  - `paper2/`: This Version 2.0 unified paper (`PAPER.md`, Korean `PAPER_ko.md`), `README.md`, and 4 verified figures (`figures/fig1–fig4`).
- **Edition 2 & Edition 3 Archive (`isolesta-hue/recursive-improvement-experiment`, private working repo)**:
  - Branch `claude/github-code-file-check-wf2nkg` (final commit `9737f84`, `SAVEPOINTS.md` 2026-12-10, Findings `1–409`, `dami2/`, `dami3/`, `savepoints/2026-12-10/`).
  - Sealed Exam `v3` & `v4` manifests and `v4/RESULTS.md` reside in `isolesta-hue/shared-curriculum` (`exam/v3/`, `exam/v4/`); seed phrases and keys remain sealed per `Q67 (a)`.
- **Edition 4 / Helix v6.0 Base Locked (`isolesta-hue/coord-space-ai`, private working repo, tag `v6.0-locked` / `0da560c`)**:
  - `src/coord_space/dna_vault/` (`vault_registry.json`, `acoustic_wave_memory.py`, `hybrid_constellation_memory.py`, `g2_text_prop.py`, `prim_constellation_prop.py`, `bat_sonar_radar.py`, `shader_pipeline_ops.py`).
  - Verification scripts: `verify_step1_dna_vault.py`, `verify_acoustic_wave_memory.py`, `verify_bat_sonar_local.py`, `verify_shader_pipeline_local.py`, `run_phase5_dirC_3seed_lock.py`, `run_phase9a_bat_sonar_gpu.py`, `run_phase9b_shader_gpu.py`, `run_phase10_v60_3seed_lock.py`.

---

## 9. Authorship and AI-Use Statement

**Author**: **isolesta-hue** (Independent Researcher) is the sole human author and bears full responsibility for all content — every research question, conceptual insight (internal imitation, coordinate-centered world models, Riemann-Zeta/Fourier wave memory, MP3/ANC/Shazam acoustic memory, Prim expanding island, Origin `'Self'` Bat Sonar radar, GPU shader Early-Z/DoF/skinning, and formal definition/axiom framing), pass line, and Stage-1 promotion or archival decision. AI systems are not authors; their roles are disclosed transparently:

- **Editions 1–3, Sealed Exams v1–v4, and Paper 1.0 / Savepoint v2**: **Claude (Anthropic)** via Claude Code designed and wrote code, executed experiments, maintained pre-registration ledgers (`Findings 1–409`), and drafted Paper 1.0 under the author's direction.
- **Edition 4 (`Helix v4 → v5.5 → v6.0`), Phase 5–10 3-Seed GPU Verification, DNA Vault Governance, and Paper 2.0**: **Gemini / Antigravity (Google)** implemented the differentiable wave-physics, acoustic, Bat Sonar, and shader modules in `coord-space-ai`, ran the 3-seed GPU verifications and null controls, locked the 10-DNA v6.0 registry upon explicit Stage-1 author approval, and drafted Paper 2.0 from verified repository records.
- **Idea Discussion**: **ChatGPT (OpenAI)** and **Gemini (Google)** were used for conceptual brainstorming; every hypothesis was tested and accepted or falsified strictly by experiment.
- **Training Data**: Every visual grid, symbolic world, episodic stream, and Korean relational benchmark was generated procedurally by deterministic seeded code; no AI-generated prose was used as training data.

---

## References (Additions to Paper 1.0)
*(For the 27 foundational references of Paper 1.0 — Baillargeon 1987, Carey & Bartlett 1978, Gleitman 1990, Ha & Schmidhuber 2018, Howard & Kahana 2002, Lake et al. 2017, Levelt 1989, McClelland et al. 1995, McCloskey & Cohen 1989, Nosek et al. 2018, Schmidhuber 2003, Spelke & Kinzler 2007, Vaswani et al. 2017, Vong et al. 2024, Wilson 1927, etc. — see [`../paper1/PAPER.md`](../paper1/PAPER.md).)*

- Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models. *Advances in Neural Information Processing Systems*, 32.
- Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021). DreamCoder: Bootstrapping inductive program synthesis with wake-sleep library learning. *PLDI 2021*, 835–850.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, 1321–1330.
- Plate, T. A. (1995). Holographic reduced representations. *IEEE Transactions on Neural Networks*, 6(3), 623–641.
- Prim, R. C. (1957). Shortest connection networks and some generalizations. *Bell System Technical Journal*, 36(6), 1389–1401.
- Rohling, H. (1983). Radar CFAR thresholding in clutter and multiple target situations. *IEEE Transactions on Aerospace and Electronic Systems*, AES-19(4), 608–621.
- Wang, A. (2003). An industrial-strength audio search algorithm (Shazam). *ISMIR 2003*, 7–13.
