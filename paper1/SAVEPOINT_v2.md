# Savepoint v2 — the second sealed exam (an addendum to paper 1)

**Version 1.1 of this repository (2026-11-05).**

Paper 1.0 stays as it is. Each sealed edition of the shared exam is a savepoint of the project. When an edition brings no paper-level result, it is recorded in a file like this one and released as a new version of this repository.

## What was done
- **Edition v2** was made by the shared generator gen-v2. It has 30 lives, plus a shuffle edition: the first 10 lives with the exposure sentences shuffled within each session, and scenes, items and keys unchanged.
- **Opening**: 2026-11-02 14:41 UTC. The seed phrase was given that day. All three learners answered with runners fixed before the opening:
  - **Helix Gold** answered with its body only (converter `conv-v1`, exam code fingerprint e94db3823e0b).
  - **Helix Teal** answered with the same body as v1 (`s1+win2`). It gave two kinds of answers: *whole* (transformer plus experience-memory mix) and *alone* (transformer only).
  - **Helix Blue** answered with converter `sia-conv-v21`.
- **Grading** used the shared grader, unchanged:
  - **2026-11-03**: Helix Gold and Helix Blue were graded, and the keys and the seed phrase were published.
  - **2026-11-05**: Helix Teal was added.
    - Its answers were slow (6–7 hours per life). By the author's decision, the other two were graded first.
    - Helix Teal read no shared or sibling repository from 11-03 14:45 UTC until all its answers were in (11-04 21:40 UTC).
    - Adding its columns changed no value of the sets graded on 11-03.
- **Seed phrase**: `나는 나로써 나 스스로 나를 증명한다.`
  - `python3 -m exam.edition --phrase "…" --lives 30` regenerates every file hash of `exam/v2/manifest.json`.
  - `python3 -m exam.shuffle --edition … --lives 10` regenerates the shuffle edition.

## Results
A criterion passes the line when every one of its judged lines has its 95% Wilson lower bound at or above the line. The stage-1 verdict adds two more layers:
- (B) beat each of the 11 baselines (sign test over the 30 lives, p < 0.005);
- (C) collapse on the shuffle edition (the shuffle answers' Wilson upper bound is below the line).

| Learner | v2: passes the line | v2: all three layers | v1: passes the line |
|---|---|---|---|
| Helix Blue | **9** (C0–C7, C9) | **7** (C0, C1, C3, C4, C5, C7, C9) | 3 (C0, C2, C9) |
| Helix Gold (body only) | 0 | 0 | 0 |
| Helix Teal, whole / alone | 0 / 0 | 0 | 0 / 0 |
| 11 baselines (7 simple, 4 learned; v1 had 10, without S) | 0 | — | 0 |

- **Where Helix Blue stopped**:
  - C2 does not beat the Pursuit baseline, and it does not collapse on the shuffle edition.
  - C6 is undecided against baseline T in (B).
  - C8 fails one line: where-now in the long story, 0.882, lower bound below 0.8.
- **Two editions in a row**: C0 and C9 passed in both v1 and v2. What to call "complete" is left to each learner's session and the author.
- **Helix Gold and Helix Teal**: the only lines they pass are lines that baselines pass too (C2's end-retention ratio, C6's support pair). Both stay at 1.000 on the shuffle edition, so these scores do not come from pairing sentences with scenes.

## What the fixed bodies show about the editions
Helix Teal's body did not change between v1 and v2. Helix Gold's exam body differs from v1 only by a reader for questions with a target. With that reader off, it reproduced the v1 answers line for line. So on lines without a target it is the same body.

**Lines that moved.** Of 26 judged lines without a target, these moved (bootstrap 95% interval excluding 0, and |change| ≥ 0.05):

| Body | Lines that moved |
|---|---|
| Helix Gold | 1 |
| Helix Teal, whole | 1 |
| Helix Teal, alone | 2 |

- No moved line is shared between Helix Gold and Helix Teal.
- About 1.3 such lines are expected by chance in each body.
- No edition-wide shift is visible.

**Helix Gold's one moved line.** It was the C6 permanence pair (0.456 → 0.572).
- The same line did not move for Helix Teal (−0.017, −0.006).
- Helix Gold's answers on it are at chance in both editions (0.5), with no preference for either option.
- So it is not an edition effect.

**Helix Blue's split.** Helix Blue split its own change from its v1 body:
- The forms it fixed after v1 rose from 0.601 to 0.965.
- The forms it did not touch went from 0.983 to 0.986, near the ceiling.
- So the fixes carried over to new items and new lives of the same forms.

## Weak lines of the exam (what v2 showed about the exam itself)
1. **C6 support prediction, support pair and permanence pair.** The simple baseline T passes these alone (0.956, 0.956, 0.950).
2. **C2 "heard once, right after".**
   - The right option is the one seen most often in the exposure in 0.506 of the items (chance 0.333).
   - Sentence-statistics baselines reach 0.52–0.63, and the line does not collapse on the shuffle edition.
3. **C2 end-retention ratio.** Five baselines pass it.
4. **C4 emptied-box pair.** Baselines T and S reach 0.613.

Changes for edition v3 are being discussed. Nothing is decided yet.

## Progress since v1 outside the sealed exam (not sealed — each learner's own world)
These results were measured in each learner's own worlds, not by a sealed edition.
- **Helix Gold**: findings 174–199 in `helix_gold/README.md`. Examples:
  - a device that learns from heard stories the readings a gravity part was given (finding 194);
  - a counting bridge that maps names to things in a world where nobody points (finding 199).
- **Helix Blue** and **Helix Teal**: see their own records.

## Files added in this version
- `exam/v2/` and `exam/v2_shuffle/`: the editions, keys, manifests and `exam/v2/RESULTS.md`; the generator and grader as they were at v2's opening (since v1: the C4 emptied-box pair fix, baseline S, the shuffle tool `exam/shuffle.py`, `exam_spec/report_only.json`).
- `answers/v2/` and `answers/v2_shuffle/`: `helix_gold/`, `helix_teal/whole/` and `helix_teal/alone/`, `helix_blue/` — the graded answer sets.
- `helix_gold/`: Helix Gold's code and records brought up to date (findings up to 199), and `helix_gold/exam_grade_v2/` (the grader's full output).
- This file, and its Korean version `SAVEPOINT_v2_ko.md`.
- **Check it**: regenerate the edition from the seed phrase (above); unpack the answers (`gunzip -k answers/v2/*/*.jsonl.gz answers/v2/helix_teal/*/*.jsonl.gz`, the same under `answers/v2_shuffle/`); then run `python3 -m exam.grade --edition exam/v2 --report-only exam_spec/report_only.json --answers helix_gold=answers/v2/helix_gold helix_blue=answers/v2/helix_blue helix_teal_whole=answers/v2/helix_teal/whole helix_teal_alone=answers/v2/helix_teal/alone --shuffle-edition exam/v2_shuffle --shuffle helix_gold=answers/v2_shuffle/helix_gold helix_blue=answers/v2_shuffle/helix_blue helix_teal_whole=answers/v2_shuffle/helix_teal/whole helix_teal_alone=answers/v2_shuffle/helix_teal/alone`.
