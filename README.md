# Learning from Its Own Input — paper 1 and its release files

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23585254.svg)](https://doi.org/10.5281/zenodo.23585254)

**isolesta-hue** (Independent Researcher)

This repository releases the first paper of a small, hobby research project on learners that try to improve *how* they learn, together with everything needed to check its numbers: the code of the main learner, the shared sealed exam (generator, grader, the opened edition and its keys) and every graded answer set.

- **Paper**: [`paper1/PAPER.pdf`](paper1/PAPER.pdf) ([Markdown](paper1/PAPER.md)) · Korean translation [`paper1/PAPER_ko.pdf`](paper1/PAPER_ko.pdf) ([Markdown](paper1/PAPER_ko.md))
- **Archived copy and DOI**: Zenodo, [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254) (version 1.0; each later GitHub release gets its own DOI).
- **Savepoint v2 (version 1.1, 2026-11-05)**: the second sealed exam, recorded as an addendum to paper 1 — [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) (Korean: [`paper1/SAVEPOINT_v2_ko.md`](paper1/SAVEPOINT_v2_ko.md)). The paper itself is unchanged.
- 한국어 안내: [`README_ko.md`](README_ko.md)

## In one paragraph
Infants first keep what they hear and see, then try to produce it from memory and correct themselves until it matches: the input is its own answer. Helix Gold is a small learner built around this internal imitation — memory first, connections without outside feedback, and a closed loop that tunes *how* it learns and keeps a change only when its own test says it is better. We gave it logic borrowed from infant learning (a world model read off its own first-hand moments on a grid centred on the self, per-object state, re-reading before speaking) and measured each piece by switching it off, pre-registered, over 30–100 seeds. The closed loop meets its pre-registered completion criterion, but the effect is small next to the designed logic, and rules outside the design are not learned. On a shared sealed exam taken by three independently built learners, Helix Gold's general body passed 0 of 10 criteria; a diagnosis rules out the most obvious cause and points to how names are asked. The paper reports this as an honest case of non-transfer.

## The three learners
| Public name | Body | Working name (in code, records and review files) |
|---|---|---|
| **Helix Gold** | GRA — memory parts split by role, plus a self-tuning method layer | Voyager (its session: "Dami") |
| **Helix Teal** | a small transformer | Pioneer ("Ara") |
| **Helix Blue** | BatonNet — a brain-principle grid with hippocampus-like memory | New Horizons ("Sia") |

The paper uses the public names. Code comments and research records keep the working names, because the records cite them.

## What is here
| Folder | Contents |
|---|---|
| `paper1/` | the paper, its Korean translation, the figures and the script that draws them from recorded results, the review history (three reviews and the change log), and the savepoint records of later sealed editions (`SAVEPOINT_v2.md`) |
| `exam/`, `exam_spec/`, `exam_dev/` | the shared exam: generator, grader, simple and learned baselines, the specification, the opened editions **v1** (`exam/v1/`: 30 lives, the keys, the manifest, the results, the path check) and **v2** (`exam/v2/`: 30 lives, the keys, the manifest, the results; `exam/v2_shuffle/`: its shuffle edition, 10 lives), and the development editions |
| `answers/v1/`, `answers/v2/`, `answers/v2_shuffle/` | the graded answer sets of each opened edition: `helix_gold/` (body only), `helix_teal/whole/` and `helix_teal/alone/`, `helix_blue/` |
| `helix_gold/` | Helix Gold's code, every result file (`*.out`), the pre-registrations and design notes, the research record (`README.md`, numbered findings, in Korean), the ledger (`LEDGER.md`) and the grader's full outputs (`exam_grade_v1/`, `exam_grade_v2/`) |
| `archive/2026-10-07/` | earlier release-preparation drafts, superseded by paper 1 |

Helix Blue's body is released in the companion repository [`isolesta-hue/paper-brain-inspired-bionet`](https://github.com/isolesta-hue/paper-brain-inspired-bionet). Helix Teal's and Helix Blue's exam runners will be added in a later version. Editions of the exam that have not been opened are not released: their seed phrases do not exist before the opening day.

## Reproducing
Environment used: Python 3.11, PyTorch 2.14.0, NumPy 2.4.6, CPU only. Answers and results are identical to the last digit only with every BLAS library on one thread:
```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```
- **Regenerate edition v1 and check it**: edition v1 was made by the generator gen-v1, which is the code of release v1.0 (git tag `v1.0`; the code here is gen-v2, made for v2). In a checkout of `v1.0`: `python3 -m exam.edition --phrase "아는 것이 힘이다." --lives 30 --out /tmp/v1_check` — every file hash in the new `manifest.json` equals `exam/v1/manifest.json`.
- **Regenerate edition v2 and check it** (this code): `python3 -m exam.edition --phrase "나는 나로써 나 스스로 나를 증명한다." --lives 30 --out /tmp/v2_check`, then `python3 -m exam.shuffle --edition /tmp/v2_check --out /tmp/v2s_check --lives 10` — every file hash equals `exam/v2/manifest.json` and `exam/v2_shuffle/manifest.json`.
- **Grade v1**: unpack the answer files (`gunzip -k answers/v1/*/*.jsonl.gz answers/v1/helix_teal/*/*.jsonl.gz`), then `python3 -m exam.grade --edition exam/v1 --report-only exam_spec/report_only_v1.json --answers helix_gold=answers/v1/helix_gold helix_blue=answers/v1/helix_blue helix_teal_whole=answers/v1/helix_teal/whole helix_teal_alone=answers/v1/helix_teal/alone`. `report_only_v1.json` is the list in force when v1 was graded (empty); today's grader with it gives v1's results exactly.
- **Grade v2**: the command at the end of [`paper1/SAVEPOINT_v2.md`](paper1/SAVEPOINT_v2.md) (report-only list `exam_spec/report_only.json`: the two solidity lines, decided before v2).
- **Baselines**: `python3 -m exam.baselines --edition exam/v1 --out DIR` (simple; this code adds S, used from v2) and `python3 -m exam.learned --edition exam/v1 --out DIR` (four learned; about a day on four CPUs). Their answer files are not included; they are regenerated by these commands.
- **Helix Gold's results**: each finding in `helix_gold/README.md` names its runner (`run_*.py`, usually `python3 run_xxx.py <seeds> [workers]`) and its output file (`*.out`). Run from `helix_gold/`.

## License
- Code: MIT ([`LICENSE`](LICENSE)).
- Text, figures and records (the paper, `*.md`, `*.out`, answer files): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Authorship and AI use
The author, isolesta-hue, is the sole human author and is responsible for all content: the research questions, the decisions, the pass lines and every go/no-go. AI systems are not authors. Claude (Anthropic), through Claude Code, designed and wrote the code, ran the experiments, kept the records and drafted the paper under the author's direction — one assistant session per learner, each with its own repository. ChatGPT (OpenAI) and Gemini (Google) were used for idea discussion. Every world, story and test item the learners met was produced by code; no text written by an AI system was used as training material.

## Citation
isolesta-hue (2026). *Learning from Its Own Input: A Small Self-Tuning Learner, Its Infant-Inspired Logic, and a Sealed Exam* (Version 1.0). Zenodo. [10.5281/zenodo.23585254](https://doi.org/10.5281/zenodo.23585254)

See also [`CITATION.cff`](CITATION.cff).
