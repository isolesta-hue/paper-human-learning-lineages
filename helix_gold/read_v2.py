"""Dami's v2 reading (V2_READING.md -- the rules R0-R4 fixed there before the v2 keys are published; this code was written
the same day, before the keys, and checked on the v1 edition whose keys are public: run with v1 as both sides it must give
every R1 difference 0 and the pooled accuracies of shared exam/v1/RESULTS.md's Dami column). Nothing here judges -- it
prints the values the reading describes and the predictions' checks.

Units = the shared grader's groups (exam.checks.group: criterion, kind, split, order), each item judged at the grader's own
session (exam.grade.judged_session) with the grader's own rule (exam.grade.right). Per group and edition:
  pooled accuracy, per-life accuracy, the late mean (sessions 13-16, "every" items, per life), independent units (distinct
  (life, answer)), chance (mean of 1 / candidates; 0.5 for a pair), the share of items with a target (Q20's lines).
R1 (groups whose items carry no target): v2 - v1, bootstrap over lives (each edition resampled on its own; 10,000, seed 0)
  -> "moved" (interval excludes 0 and |d| >= 0.05) / "same" (interval inside +-0.05) / "not told apart". Prediction 1: no
  judgement group (a pass line) moves, the C4 box pair and the report-only groups aside. Prediction 2: the C4 box pair's
  v2 accuracy in 0.45-0.68 (above 0.70 = wrong).
R2 (groups with a target): the same differences; prediction 3: every C8 group below 0.15 (C8 "where now" normal >= 0.30 =
  wrong); C1 / C5 / C7 "where": described.
R3 (shuffle, lives 000-009 paired): main - shuffle per life, sign count, mean with a paired bootstrap interval; the groups
  "to watch" = main mean above the best of the sentence-only baselines M / C / N (same lives) + 0.10; prediction 4: each
  group to watch has main > shuffle in >= 8 of 10 lives; prediction 5: no group with the interval's top below -0.05.
    PYTHONDONTWRITEBYTECODE=1 python3 read_v2.py --v1 EDITION ANSWERS --v2 EDITION ANSWERS [--shuffle EDITION ANSWERS]
        [--base NAME=ANSWERS ...] [--check-v1-results]
ANSWERS = a folder of life_XXX.jsonl or life_XXX.jsonl.gz. --base gives the sentence-only baselines on the v2 main edition.
"""
import argparse
import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

SHARED = "/home/user/shared-curriculum"
sys.path.insert(0, SHARED)
sys.dont_write_bytecode = True
from exam.checks import group, pass_line  # noqa: E402
from exam.grade import LAST, judged_session, right  # noqa: E402

REPORT_ONLY = {(6, "solidity pair"), (6, "solidity prediction")}
B = 10_000


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def answers_of(folder, life):
    for p in (os.path.join(folder, f"{life}.jsonl"), os.path.join(folder, f"{life}.jsonl.gz")):
        if os.path.exists(p):
            return {(r["id"], int(r["after_session"])): r for r in load(p)}
    return None


def edition_values(edition, answers, lives=None):
    """per group: {'life': {life: acc}, 'late': {life: mean over sessions 12-15}, 'units', 'chance', 'target', 'n'} + pooled"""
    lives = lives or sorted(d for d in os.listdir(os.path.join(edition, "lives")) if d.startswith("life_"))
    G = defaultdict(lambda: {"life": {}, "late": {}, "units": set(), "ch": [], "tg": [], "ok": 0, "n": 0})
    for life in lives:
        items = {it["id"]: it for it in load(os.path.join(edition, "lives", life, "items.jsonl"))}
        keys = load(os.path.join(edition, "keys", f"{life}.jsonl"))
        rows = answers_of(answers, life)
        if rows is None:
            sys.exit(f"no answers for {life} in {answers}")
        per = defaultdict(lambda: [0, 0])
        late = defaultdict(lambda: [0, 0])
        for k in keys:
            it, g = items[k["id"]], group(k)
            ok = right(it, k, rows.get((k["id"], judged_session(k["when"]))))
            per[g][0] += ok
            per[g][1] += 1
            G[g]["ok"] += ok
            G[g]["n"] += 1
            G[g]["units"].add((life, json.dumps(k["answer"], ensure_ascii=False, sort_keys=True)))
            G[g]["ch"].append(0.5 if it["format"] == "pair" else 1.0 / max(1, len(it.get("candidates") or [1])))
            G[g]["tg"].append("target" in it["question"])
            if k["when"] == "every":
                for s in range(LAST - 3, LAST + 1):
                    late[g][0] += right(it, k, rows.get((k["id"], s)))
                    late[g][1] += 1
        for g, (a, n) in per.items():
            G[g]["life"][life] = a / n
        for g, (a, n) in late.items():
            G[g]["late"][life] = a / n
    out = {}
    for g, d in G.items():
        out[g] = {"life": d["life"], "late": d["late"], "units": len(d["units"]), "chance": float(np.mean(d["ch"])),
                  "target": float(np.mean(d["tg"])), "pooled": d["ok"] / d["n"], "n": d["n"]}
    return out


def boot_unpaired(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), (B, len(a)))
    ib = rng.integers(0, len(b), (B, len(b)))
    d = b[ib].mean(1) - a[ia].mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def boot_paired(d, rng):
    d = np.asarray(d, float)
    i = rng.integers(0, len(d), (B, len(d)))
    m = d[i].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sign_p(pos, neg):
    n, k = pos + neg, min(pos, neg)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def name(g):
    c, k, sub, order = g
    return f"C{c} {k}" + (f" [{sub}]" if sub else "") + (" (order)" if order else "")


def word(lo, hi, d):
    if (lo > 0 or hi < 0) and abs(d) >= 0.05:
        return "MOVED"
    if lo >= -0.05 and hi <= 0.05:
        return "same"
    return "not told apart"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", nargs=2, required=True)
    ap.add_argument("--v2", nargs=2, required=True)
    ap.add_argument("--shuffle", nargs=2)
    ap.add_argument("--base", action="append", default=[])
    ap.add_argument("--check-v1-results", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    v1, v2 = edition_values(*a.v1), edition_values(*a.v2)
    if a.check_v1_results:                          # RESULTS.md's Dami column, pooled (shared exam/v1/RESULTS.md)
        want = {(1, "new combination who"): 0.468, (1, "new combination what"): 0.390, (9, "scene -> word"): None}
        for (c, k), w in want.items():
            gs = [g for g in v1 if g[0] == c and g[1] == k and not g[3]]
            print(f"check v1 pooled {c} {k}: " + ", ".join(f"{name(g)} {v1[g]['pooled']:.3f}" for g in gs)
                  + (f" (RESULTS {w})" if w is not None else ""), flush=True)
    print("== R1 / R2: v2 - v1 per group (bootstrap over lives, unpaired); late = sessions 13-16 ('every' items)")
    p1_wrong, p3_wrong = [], []
    for g in sorted(set(v1) & set(v2), key=lambda x: (x[0], x[1], x[2], x[3])):
        x, y = v1[g], v2[g]
        lv = [x["life"][l] for l in sorted(x["life"])]
        lw = [y["life"][l] for l in sorted(y["life"])]
        d, lo, hi = boot_unpaired(lv, lw, rng)
        w = word(lo, hi, d)
        late1 = np.mean(list(x["late"].values())) if x["late"] else float("nan")
        late2 = np.mean(list(y["late"].values())) if y["late"] else float("nan")
        tg = y["target"] >= 0.5
        judged = pass_line(g) is not None and (g[0], g[1]) not in REPORT_ONLY
        box = g[0] == 4 and "pair" in g[1]
        tag = "R2" if tg else ("R1-C4pair" if box else ("R1" if judged else "R1-report"))
        print(f"{tag:9s} {name(g):55s} v1 {x['pooled']:.3f} v2 {y['pooled']:.3f} d {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {w:15s}"
              f" late v1 {late1:.3f} v2 {late2:.3f} units {x['units']}/{y['units']} chance {y['chance']:.3f}", flush=True)
        if tag == "R1" and w == "MOVED":
            p1_wrong.append(name(g))
        if box and not (0.45 <= y["pooled"] <= 0.68):
            print(f"   prediction 2: C4 box pair v2 {y['pooled']:.3f} outside 0.45-0.68"
                  + (" -- above 0.70: WRONG" if y["pooled"] > 0.70 else ""), flush=True)
        if tg and g[0] == 8 and y["pooled"] >= 0.15:
            p3_wrong.append(f"{name(g)} {y['pooled']:.3f}")
    print(f"prediction 1 (no untargeted judgement group moves): {'holds' if not p1_wrong else 'WRONG: ' + '; '.join(p1_wrong)}")
    print(f"prediction 3 (every C8 group below 0.15): {'holds' if not p3_wrong else 'WRONG: ' + '; '.join(p3_wrong)}")
    if a.shuffle:
        lives = [f"life_{i:03d}" for i in range(10)]
        main_, shuf = edition_values(a.v2[0], a.v2[1], lives), edition_values(a.shuffle[0], a.shuffle[1], lives)
        base = {}
        for spec in a.base:
            n, folder = spec.split("=", 1)
            base[n] = edition_values(a.v2[0], folder, lives)
        print("== R3: main - shuffle, lives 000-009 paired")
        p4_wrong, p5_wrong = [], []
        for g in sorted(set(main_) & set(shuf), key=lambda x: (x[0], x[1], x[2], x[3])):
            dm = [main_[g]["life"][l] - shuf[g]["life"][l] for l in lives if l in main_[g]["life"] and l in shuf[g]["life"]]
            m, lo, hi = boot_paired(dm, rng)
            pos, neg = sum(v > 0 for v in dm), sum(v < 0 for v in dm)
            mm = float(np.mean([main_[g]["life"][l] for l in lives if l in main_[g]["life"]]))
            bb = max((float(np.mean([b[g]["life"][l] for l in lives if l in b[g]["life"]])) for b in base.values() if g in b),
                     default=float("nan"))
            watch = bb == bb and mm > bb + 0.10
            print(f"{'WATCH' if watch else '     '} {name(g):55s} main {mm:.3f} best M/C/N {bb:.3f} d {m:+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}] {pos}:{neg} p={sign_p(pos, neg):.4f}", flush=True)
            if watch and pos < 8:
                p4_wrong.append(name(g))
            if hi < -0.05:
                p5_wrong.append(name(g))
        print(f"prediction 4 (every group to watch: main > shuffle in >= 8 of 10): "
              f"{'holds' if not p4_wrong else 'WRONG: ' + '; '.join(p4_wrong)}")
        print(f"prediction 5 (no group with shuffle > main by > 0.05): {'holds' if not p5_wrong else 'WRONG: ' + '; '.join(p5_wrong)}")


if __name__ == "__main__":
    main()
