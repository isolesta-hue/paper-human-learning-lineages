"""Dami's v2 reading, the error-grain lines (V2_READING.md "틀리는 결", 실-8 (4); written 11-03 after the v2 keys were
published and after read_v2.py's run -- a description, not a judgement; nothing here changes a decision of V2_READING.md
except by what it describes). Per judgement group of the shared grader (exam.checks.group; report-only groups left out), the
item judged at the grader's own session (exam.grade.judged_session), Dami's v1 and v2 answers, pooled over all lives and items:
  acc (exam.grade.right), chance (mean 1 / candidates; 0.5 for a pair);
  tie = rows whose top score is shared (the grader counts them wrong -- an abstention, not a choice);
  where the wrong CHOICES go (rows with one top candidate that is wrong): pos = the share of them on the commonest candidate
  POSITION in the item's list (1 / number of candidates if spread evenly); word = the share on the single commonest wrong
  candidate name across the group (high = the same answer every time, whatever the item); for pairs: the share of wrong rows.
Grain words (실-8 (4)): near chance and spread = none; below chance with the same wrong answer = mistaken rule; ties = blocked.
    PYTHONDONTWRITEBYTECODE=1 python3 grain_v2.py > grain_v2.out
"""
import gzip
import json
import os
import sys
from collections import Counter, defaultdict

SHARED = "/home/user/shared-curriculum"
sys.path.insert(0, SHARED)
sys.dont_write_bytecode = True
from exam.checks import group, pass_line  # noqa: E402
from exam.grade import judged_session, right  # noqa: E402

REPORT_ONLY = {(6, "solidity pair"), (6, "solidity prediction")}


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_of(folder, life):
    for p in (os.path.join(folder, f"{life}.jsonl"), os.path.join(folder, f"{life}.jsonl.gz")):
        if os.path.exists(p):
            return {(r["id"], int(r["after_session"])): r for r in load(p)}
    sys.exit(f"no answers for {life} in {folder}")


def grain(edition, answers):
    G = defaultdict(lambda: {"ok": 0, "n": 0, "tie": 0, "ch": [], "pos": Counter(), "word": Counter(), "wrong": 0})
    for life in sorted(d for d in os.listdir(os.path.join(edition, "lives")) if d.startswith("life_")):
        items = {it["id"]: it for it in load(os.path.join(edition, "lives", life, "items.jsonl"))}
        keys = load(os.path.join(edition, "keys", f"{life}.jsonl"))
        rows = rows_of(answers, life)
        for k in keys:
            g = group(k)
            if pass_line(g) is None or (g[0], g[1]) in REPORT_ONLY:
                continue
            it, row = items[k["id"]], rows.get((k["id"], judged_session(k["when"])))
            d = G[g]
            ok = right(it, k, row)
            d["ok"] += ok
            d["n"] += 1
            cands = it.get("candidates") or []
            d["ch"].append(0.5 if it["format"] == "pair" else 1.0 / max(1, len(cands)))
            if ok or row is None or "scores" not in row or not row["scores"]:
                continue
            sc = row["scores"]
            if it["format"] == "pair":
                d["wrong"] += 1
                continue
            best = max(float(v) for v in sc.values())
            tops = [c for c, v in sc.items() if float(v) == best]
            if len(tops) != 1:
                d["tie"] += 1
                continue
            d["wrong"] += 1
            if tops[0] in cands:
                d["pos"][cands.index(tops[0])] += 1
            d["word"][tops[0]] += 1
    return G


def name(g):
    c, k, sub, order = g
    return f"C{c} {k}" + (f" [{sub}]" if sub else "") + (" (order)" if order else "")


def main():
    eds = {"v1": (f"{SHARED}/exam/v1", "exam_answers/v1"), "v2": (f"{SHARED}/exam/v2", "exam_answers/v2")}
    res = {v: grain(*a) for v, a in eds.items()}
    print("group | v1: acc / chance / tie / wrong->top position / wrong->top name | v2: the same")
    for g in sorted(set(res["v1"]) | set(res["v2"]), key=lambda x: (x[0], x[1], x[2], x[3])):
        out = []
        for v in ("v1", "v2"):
            d = res[v].get(g)
            if not d or not d["n"]:
                out.append("-")
                continue
            ch = sum(d["ch"]) / len(d["ch"])
            w = d["wrong"]
            pos = (max(d["pos"].values()) / w) if d["pos"] and w else float("nan")
            word = (d["word"].most_common(1)[0][1] / w) if d["word"] and w else float("nan")
            out.append(f"{d['ok'] / d['n']:.3f} / {ch:.3f} / tie {d['tie'] / d['n']:.3f} / pos {pos:.2f} / name {word:.2f} (n {d['n']})")
        print(f"{name(g):50s} | {out[0]} | {out[1]}", flush=True)


if __name__ == "__main__":
    main()
