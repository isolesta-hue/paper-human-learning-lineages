"""check (2026-10-28, before the next edition; written before it is run): the 24th sibling reading found Dami's exam-code
fingerprint changed since the readiness line of 10-27 (b4decd12b071, commit faa9fa7a) -> 64b3935e8151 now. Modules that
run_exam.py loads changed since: data_ascii.py (D72 subject 5 -- the relation world @d72rel / @d72tick and its story
editions @d72srel / @d72stick, built only when asked for), worldmodel.py (the time-axis part "+timeline" and T2's
"+tlwhen" / "+tlpred" -- they act only under those flags, which the exam body does not use), run_long.py (the flags and
the probes' records, only in those worlds). The exam answers must not change: run_exam.exam_life on the v1 exam life_000,
2 sessions, with the fingerprinted code (faa9fa7a, extracted to OLD_DIR) and with the code now -- the two answer files must
be equal row for row. If they are, Dami's readiness line in the shared STAGE1.md gets the new fingerprint (answers as
b4decd12b071, e47ec429e243 and 09a331ed9c14); if not, the change is not used for the exam until the difference is
understood.
    python3 check_exam_fp_t2.py OLD_DIR OUT_DIR"""
import json
import os
import subprocess
import sys

old, out = sys.argv[1], sys.argv[2]
life = "/home/user/shared-curriculum/exam/v1/lives/life_000"
os.makedirs(out, exist_ok=True)
code = ("import sys; sys.path.insert(0, {d!r}); import run_exam as RE; "
        "RE.exam_life({life!r}, {o!r}, seed=0, n_sessions=2)")
here = os.path.dirname(os.path.abspath(__file__))
fp = {}
for name, d in (("old", old), ("new", here)):
    fp[name] = subprocess.run([sys.executable, "exam_fingerprint.py"], cwd=d, capture_output=True, text=True,
                              check=True).stdout.split()[0]
    o = os.path.join(out, f"{name}_life_000.jsonl")
    subprocess.run([sys.executable, "-c", code.format(d=d, life=life, o=o)], cwd=d, check=True)
a = [json.loads(l) for l in open(os.path.join(out, "old_life_000.jsonl"))]
b = [json.loads(l) for l in open(os.path.join(out, "new_life_000.jsonl"))]
print(f"fingerprints old {fp['old']} new {fp['new']}")
print("rows", len(a), len(b), f"new code ({fp['new']}) == fingerprinted code ({fp['old']}):", a == b)
