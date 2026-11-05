"""Dami's v2 reading, R0 (2026-11-03, written before it is run and before the v2 keys are published -- it reads no v2 answer and
no v2 key): the body that answered v2 (exam-code fingerprint e94db3823e0b) must be the body that answered v1 (0551dd3a140d)
except for Q20 (10-21: the query also carries the item's target). The fingerprint chain since Q20 was checked step by step
on 2 sessions of the v1 life_000 (check_exam_fp_*.out: 970dacab9e36 -> ... -> e94db3823e0b, every step equal); this check
closes the chain against Dami's REAL v1 answers (exam_answers/v1/life_000.jsonl.gz, made on the opening day 10-19):
  A. the code now with READ_TARGET = False (the v1 reading) on the v1 life_000, sessions 0-1 -> must equal, row for row, the
     first rows of Dami's v1 answers (the rows of sessions 0-1);
  B. the code now as it is (READ_TARGET = True, the v2 reading) -> the rows of items WITHOUT a target must equal A's; the rows
     of items WITH a target (slots "where", "where now", "where before") may differ -- counted.
PASS = A equal and B's untargeted rows equal. Then the v2 reading may say: Dami's v1 -> v2 change on the untargeted lines is
the edition's share alone (the same body), and the targeted lines carry Q20 too (V2_READING.md R0).
    PYTHONDONTWRITEBYTECODE=1 python3 check_v2_body.py OUT_DIR > check_v2_body.out
"""
import gzip
import json
import os
import subprocess
import sys

LIFE = "/home/user/shared-curriculum/exam/v1/lives/life_000"
V1 = "exam_answers/v1/life_000.jsonl.gz"
CODE = ("import run_exam as RE; RE.READ_TARGET = {rt}; "
        "RE.exam_life({life!r}, {o!r}, seed=RE.life_seed({life!r}), n_sessions=2)")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fp = subprocess.run([sys.executable, "exam_fingerprint.py"], capture_output=True, text=True, check=True).stdout.split()[0]
    print(f"exam-code fingerprint now: {fp}", flush=True)
    rows = {}
    for name, rt in (("A_read_target_off", False), ("B_as_is", True)):
        o = os.path.join(out, f"{name}.jsonl")
        subprocess.run([sys.executable, "-c", CODE.format(rt=rt, life=LIFE, o=o)], check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        rows[name] = [json.loads(l) for l in open(o, encoding="utf-8")]
    a, b = rows["A_read_target_off"], rows["B_as_is"]
    v1 = []
    with gzip.open(V1, "rt", encoding="utf-8") as f:
        for l in f:
            if len(v1) == len(a):
                break
            v1.append(json.loads(l))
    sess = sorted({r.get("after_session") for r in a})
    print(f"A: {len(a)} rows (sessions {sess}); Dami's v1 answers, first {len(v1)} rows: equal row for row: {a == v1}", flush=True)
    items = {}
    for l in open(os.path.join(LIFE, "items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["id"]] = "target" in it["question"]
    same_untargeted = all(x == y for x, y in zip(a, b) if not items[x["id"]])
    n_t = sum(items[x["id"]] for x in a)
    n_t_diff = sum(1 for x, y in zip(a, b) if items[x["id"]] and x != y)
    ids_same = [x["id"] for x in a] == [y["id"] for y in b]
    print(f"B: {len(b)} rows, ids in the same order: {ids_same}; untargeted rows equal to A: {same_untargeted}; "
          f"targeted rows {n_t}, of them different from A: {n_t_diff}", flush=True)
    ok = a == v1 and ids_same and same_untargeted
    print(f"R0: {'PASS -- the v2 body is the v1 body except the target reading (Q20)' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
