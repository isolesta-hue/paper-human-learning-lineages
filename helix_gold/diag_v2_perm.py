"""Read-only diagnostic (11-05, after Ara's v2 answers): the one R1 line that "moved" in Dami's v2 reading -- C6 permanence
pair, 0.456 -> 0.572 (+0.117 [+0.022, +0.211]; read_v2.out, finding 195) -- did NOT move for Ara's same body (whole -0.017
[-0.072, +0.039], alone -0.006 [-0.061, +0.050]; read_v2_ara_whole.out / read_v2_ara_alone.out -- read_v2.py on Ara's
public v1 and v2 answers, pioneer branch 6a295709). V2_READING.md R1's rule, fixed before the keys:
"only Dami moved -> read the Dami-side cause as 틀리는 결 (CLAUDE.md 실-8 (4))". This prints, per answer set and edition, for
the judged C6 permanence pair items (each at the grader's judged session, the grader's own rule exam.grade.right):
  - accuracy and chance (0.5);
  - where the wrong answers go: the share of items where the set scores option A above B (position preference), the share
    of keys with "possible" = A, and the accuracy split by the key's position (possible = A / possible = B);
  - a tie count (A == B scores; the grader counts a tie as wrong).
If a set answers by position (no content), its accuracy follows the edition's share of "possible = A" keys, and a body that
knows the answer is not moved by that share -- then the fixed-body control (Ara) cannot see this edition effect.
Nothing is judged here; the reading goes to README (finding 195's addendum).
    PYTHONDONTWRITEBYTECODE=1 python3 diag_v2_perm.py NAME=V1_ANSWERS:V2_ANSWERS ...
"""
import os
import sys
from collections import Counter

SHARED = "/home/user/shared-curriculum"
sys.path.insert(0, SHARED)
sys.dont_write_bytecode = True
from exam.checks import group  # noqa: E402
from exam.grade import judged_session, right  # noqa: E402

import read_v2 as R  # noqa: E402

EDS = {"v1": os.path.join(SHARED, "exam", "v1"), "v2": os.path.join(SHARED, "exam", "v2")}
LINE = (6, "permanence pair", "", "")


def read(edition, answers):
    c = Counter()
    for life in sorted(d for d in os.listdir(os.path.join(edition, "lives")) if d.startswith("life_")):
        items = {it["id"]: it for it in R.load(os.path.join(edition, "lives", life, "items.jsonl"))}
        rows = R.answers_of(answers, life)
        for k in R.load(os.path.join(edition, "keys", f"{life}.jsonl")):
            if group(k) != LINE:
                continue
            it, r = items[k["id"]], rows.get((k["id"], judged_session(k["when"])))
            ok = right(it, k, r)
            sc = (r or {}).get("scores") or {}
            a, b = float(sc.get("A", 0.0)), float(sc.get("B", 0.0))
            pos = k["answer"]["possible"]
            c["n"] += 1
            c["ok"] += ok
            c["a_high"] += a > b
            c["tie"] += a == b
            c["poss_A"] += pos == "A"
            c[f"n_{pos}"] += 1
            c[f"ok_{pos}"] += ok
    return c


def main():
    print("C6 permanence pair (judged items, the grader's session and rule)")
    print("set      ed  n    acc    A>B    tie    keys possible=A   acc|possible=A   acc|possible=B")
    for arg in sys.argv[1:]:
        name, _, both = arg.partition("=")
        v1, _, v2 = both.partition(":")
        for ed, ans in (("v1", v1), ("v2", v2)):
            c = read(EDS[ed], ans)
            f = lambda x, n: x / n if n else float("nan")  # noqa: E731
            print(f"{name:8s} {ed}  {c['n']:3d}  {f(c['ok'], c['n']):.3f}  {f(c['a_high'], c['n']):.3f}  "
                  f"{f(c['tie'], c['n']):.3f}  {f(c['poss_A'], c['n']):.3f}             "
                  f"{f(c['ok_A'], c['n_A']):.3f} (n {c['n_A']})      {f(c['ok_B'], c['n_B']):.3f} (n {c['n_B']})")


if __name__ == "__main__":
    main()
