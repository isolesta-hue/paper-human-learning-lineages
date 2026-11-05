"""D81 (나) -- the max brain (body settings) for the sealed exam v2 (2026-10-29; written and fixed BEFORE any development life
of the candidates; D81_DESIGN.md).

The user (10-22, ledger D81): "인간몫이나 외부몫등의 구분없이 모든 부품과 구조와 로직을 동원한 모델 전체의 최대성능도 테스트해서
비교군중 하나로 보였으면" -> "응, 그렇게 진행해줘."; checked 10-28: Dami's world model (every part sits on it) cannot attach to the
exam's input (conv-v1 kinds at / word / picture / boundary; WorldBooks needs from / to / verb / name); the user (10-29, Q35):
"응, 너의 추천대로 그렇게 진행해줘." -> v2 = (가) the learning brain + (나) the max brain (body settings); (다) the parts' adapter
after v2 (D81b).
What: the exam body (run_exam.exam_life) as it is, with the session settings a person chooses on development editions --
the knobs Dami's method layer chooses for itself in her worlds but cannot run in the exam body. Candidates (exam_max.py,
fixed before this): S0 = none (the learning brain), S1 = the majority of Dami's own method layer at the end of the base
brain's six lives in the bell world and "@sp" (lr 0.03, review 0.75, cue_pure, setter "random"), S2 = review 1.0, S3 = the
four picture-word template repairs on.
SCORE: the shared grader's (exam.grade) verdict entries for Dami -- every entry with an "acc" and a pass "line" (the cells the
pass lines read; "(reported)" entries and the end / right-after ratio left out) -- their MEAN; per-criterion entries reported.
STAGES (each fixed here):
  smoke   -- each of S1-S3 on a scrambled copy of dev1000 life_000 (words removed, nothing learnable), 2 sessions: no error,
             the same number of answer rows as S0's (mechanics only, no score).
  choose  -- development editions dev1000 (the shared one) and dev1001 (made here by the shared generator, read-only:
             `python3 -m exam.edition --dev 1001 --lives 2`), 2 lives each; S0-S3 answer every life; SCORE per edition, the
             candidate's score = the mean over the two editions. The best candidate is CHOSEN when its score - S0's >= +0.02;
             else "설정 천장 = 기본값" (no second answer set on v2).
  confirm -- fresh development editions dev1101 and dev1102 (2 lives each), never used in choosing: S0 and the chosen
             candidate; the second answer set goes to v2 when chosen - S0 >= +0.01 (the same direction); else none (recorded).
Decisions: v2's second set and its settings (fixed before the edition opens, with its settings fingerprint exam_max.settings_fp).
What it assumes (실-1 (3)): 4 + 4 development lives estimate an edition's mean; four candidates; conv-v1 and the exam body
unchanged (check_exam_extra.out: extra=None answers byte for byte as before); the grader's judged cells are what the exam
measures. 실-1 (6): not innate structure, not learned content -- the HOW of learning (method-layer knobs, 설-6 (1)), fixed by a
person -> the max brain only, never the learning brain (설-7; HUMAN_SHARE "최대 뇌 전용"). In-session decisions (설-10): the
body's own (unchanged); the settings only change how each session learns. Late effect (실-1 (5)): judged at the exam's end
items (session 15) -- whole lives.
Cost: smoke 3 x 2 sessions; choose 4 x 4 lives x ~100 min CPU (~27 CPU-hours); confirm 2 x 4 lives (~13 CPU-hours); the v2
second set 30 lives (~50 CPU-hours) on the opening day. Window (HANDOFF 5-6): exam lives ~100 min -> RIE_DEADLINE window
<= 600 s.
    python3 run_d81max.py smoke
    python3 run_d81max.py choose [WORKERS=4]
    python3 run_d81max.py confirm CAND [WORKERS=4]"""
import json
import os
import subprocess
import sys

import numpy as np

import exam_max as EM
import run_exam as RE
import run_exam_day as RD
import run_long as RL

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = "/home/user/shared-curriculum"
LOCAL = os.path.join(HERE, "exam_dev_local")          # git-ignored: editions made here from their seeds
OUT = os.path.join(HERE, "exam_max_dev")              # answers, runs, grades (committed)
CANDS = ["S0"] + sorted(EM.SETTINGS)
CHOOSE_EDS, CONFIRM_EDS = (1000, 1001), (1101, 1102)
D_CHOOSE, D_CONFIRM = 0.02, 0.01


def edition(dev):
    if dev == 1000:
        return os.path.join(SHARED, "exam_dev", "dev1000")
    ed = os.path.join(LOCAL, f"dev{dev}")
    if not os.path.exists(os.path.join(ed, "manifest.json")):
        os.makedirs(LOCAL, exist_ok=True)
        subprocess.run([sys.executable, "-m", "exam.edition", "--dev", str(dev), "--lives", "2", "--out", ed], cwd=SHARED,
                       check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    RD.check_edition(ed)
    return ed


def tasks_for(dev, cand):
    ed = edition(dev)
    out = os.path.join(OUT, f"dev{dev}", cand)
    os.makedirs(os.path.join(out, "answers"), exist_ok=True)
    lives = sorted(d for d in os.listdir(os.path.join(ed, "lives")) if d.startswith("life_"))
    return [(d, os.path.join(ed, "lives", d), out, False, None, None if cand == "S0" else cand) for d in lives]


def grade(dev, cand):
    ed, out = edition(dev), os.path.join(OUT, f"dev{dev}", cand)
    g = os.path.join(out, "grade.json")
    if not os.path.exists(g):
        subprocess.run([sys.executable, "-m", "exam.grade", "--edition", ed, "--answers", f"dami={out}/answers", "--out", g],
                       cwd=SHARED, check=True, capture_output=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    v = json.load(open(g))["dami"]["verdicts"]
    cells = {f"C{c} {k}": e["acc"] for c in v for k, e in v[c].items()
             if isinstance(e, dict) and "acc" in e and e.get("line") is not None}
    return float(np.mean(list(cells.values()))), cells


def run(tasks, workers):
    got = RL.map_lives(tasks, workers, fn=RD.one_life, peak=RD.peak)
    if None in got:
        print(f"PIECE DEADLINE: {sum(g is not None for g in got)} of {len(got)} exam lives ready -- no table", flush=True)
        sys.exit(0)


def table(devs, cands):
    S = {}
    for cand in cands:
        per = [grade(dev, cand) for dev in devs]
        S[cand] = (float(np.mean([p[0] for p in per])), per)
        print(f"{cand}: score {S[cand][0]:.4f} (" + ", ".join(f"dev{d} {p[0]:.4f}" for d, p in zip(devs, per)) + ")")
    keys = sorted(S[cands[0]][1][0][1])
    for k in keys:
        print(f"  {k}: " + " | ".join(f"{c} {np.mean([p[1].get(k, np.nan) for p in S[c][1]]):.3f}" for c in cands))
    return S


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "smoke":
        life = os.path.join(edition(1000), "lives", "life_000")
        rows = {}
        for cand in CANDS:
            out = os.path.join(OUT, "smoke", cand)
            os.makedirs(out, exist_ok=True)
            src = RE.scrambled_copy(life, os.path.join(out, "smoke_input", "life_000"))
            r = RE.exam_life(src, os.path.join(out, "life_000.jsonl"), seed=0, n_sessions=2,
                             extra=None if cand == "S0" else EM.SETTINGS[cand])
            rows[cand] = r["rows"]
            print(f"smoke {cand}: rows {r['rows']}/{r['due']} keys_match {r['keys_match']} unchanged "
                  f"{r['unchanged_while_answering']} cpu {r['cpu_s']}s", flush=True)
        ok = len(set(rows.values())) == 1
        print("SMOKE PASS" if ok else f"SMOKE FAIL {rows}")
    elif stage == "choose":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        run([t for dev in CHOOSE_EDS for cand in CANDS for t in tasks_for(dev, cand)], workers)
        print(f"=== D81 (나) choose: {CANDS} on dev{CHOOSE_EDS[0]} + dev{CHOOSE_EDS[1]} (2 lives each) ===")
        S = table(CHOOSE_EDS, CANDS)
        best = max(CANDS[1:], key=lambda c: S[c][0])
        gain = S[best][0] - S["S0"][0]
        print(f"best {best} ({EM.SETTINGS[best]}): {gain:+.4f} over S0 -> "
              + (f"CHOSEN {best} (settings fingerprint {EM.settings_fp(best)}) -> confirm on dev{CONFIRM_EDS}"
                 if gain >= D_CHOOSE else "설정 천장 = 기본값 -- no second answer set on v2"))
        print("exit 0")
    elif stage == "confirm":
        cand = sys.argv[2]
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        run([t for dev in CONFIRM_EDS for c in ("S0", cand) for t in tasks_for(dev, c)], workers)
        print(f"=== D81 (나) confirm: S0 vs {cand} on fresh dev{CONFIRM_EDS[0]} + dev{CONFIRM_EDS[1]} ===")
        S = table(CONFIRM_EDS, ["S0", cand])
        gain = S[cand][0] - S["S0"][0]
        print(f"{cand} - S0 {gain:+.4f} -> " + (f"v2 SECOND ANSWER SET = {cand} {EM.SETTINGS[cand]} (settings fingerprint "
                                                 f"{EM.settings_fp(cand)})" if gain >= D_CONFIRM
                                                 else "no second answer set (recorded)"))
        print("exit 0")
