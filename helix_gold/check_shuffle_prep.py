"""Shuffle-edition format check before sealed edition v2 (2026-10-31; ledger "지금 할 일" 2 -- the form of Ara's L67 (1),
sibling reading 27; written and committed before it ran). FORMAT ONLY: no body learns, and the development cases are never
training material. The shared repository is used read only (exam.shuffle and exam.grade run there with
PYTHONDONTWRITEBYTECODE=1; every output goes under this repository's git-ignored exam_dev_local/).

What it answers: on opening day Dami answers the shuffle edition's 10 lives with the same runner and the same fingerprint
(ledger Q24 ㄱ). Does that path work for Dami's runner, converter and the shared grader's --shuffle mode?
The decision it changes: any check fails -> fix that path before v2 opens and run this check again; all pass -> the
opening-day steps stay as written (ledger item 2), nothing else changes. No new part, no new flag (실-6 not touched).

Input: the shared development edition exam_dev/dev1000 (2 lives, gen-v2). Built here: exam_dev_local/shuffle_dev1000 by
`python3 -m exam.shuffle --edition <dev1000> --out <it> --lives 10` (only 2 lives exist, so 2 are written).

PASS needs all six:
  P1 the build equals the shared record: per life (moments, sentence changed) as in exam_dev/shuffle_dev1000.out
     (life_000 1824 / 1777, life_001 1825 / 1777).
  P2 the runner reads it: run_exam_day.check_edition passes on the shuffle edition (manifest hashes, 2 lives); its manifest
     keeps the source's label and carries shuffle.source_manifest_sha256 = the sha256 of the source manifest; items and
     keys files are byte-identical to the source's; every exposure file differs from the source's.
  P3 the converter sees the same world: per life, conv-v1 on the source and on the shuffle edition gives the same number of
     moments, the same element names (sorted -- so the vocabulary and the counts of at / words / things agree), the same
     first-met session per element name, the same scene-line moments in order (as names), the same multiset of sentence
     moments in every session (as names), and the same queries (id, format, when, slot, question, target, candidates and
     options, all as names).
  P4 check_conv.py on the shuffle edition prints "ALL CHECKS PASS: True" (twice the same; records rebuilt; the oracle body
     1.000 in every format with 0 missing; the random body inside the 99% chance band; answering leaves body and world
     unchanged). It also runs on the source edition (the oracle answers there feed P5) and must pass there too.
  P5 the shared grader's shuffle mode runs: `exam.grade --edition <dev1000> --answers dami=<oracle on dev1000>
     --shuffle-edition <shuffle> --shuffle dami=<oracle on the shuffle edition>` exits 0 and prints the shuffle-edition
     block for dami. Format only: the oracle reads the keys, so the block's numbers are not results and are not printed.
  P6 the shared repository is unchanged afterwards (same HEAD, `git status --porcelain` empty).
Not run (the same argument as Ara's L67 (1)): a body life on the shuffle edition -- the path where the body hears sentences
that do not match the scenes is the runner's --smoke path (scrambled copy; the 10-17 and gen-v2 dry runs), already run, and
the runner reads the shuffle edition through the same check_edition and exam_life.
    PYTHONDONTWRITEBYTECODE=1 python3 check_shuffle_prep.py > check_shuffle_prep.out"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

sys.dont_write_bytecode = True
import conv_v1 as CV
import run_exam_day as RD

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = CV.EXAM_ROOT
SRC = os.path.join(SHARED, "exam_dev", "dev1000")
RECORD = os.path.join(SHARED, "exam_dev", "shuffle_dev1000.out")
LOCAL = os.path.join(HERE, "exam_dev_local")
SHUF = os.path.join(LOCAL, "shuffle_dev1000")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def shared_state():
    head = subprocess.run(["git", "-C", SHARED, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", SHARED, "status", "--porcelain"], capture_output=True, text=True).stdout
    return head, dirty


def stats_lines(text):
    return {m.group(1): (int(m.group(2)), int(m.group(3)))
            for m in re.finditer(r"(life_\d+): moments (\d+), sentence changed (\d+)", text)}


def named(w, t):
    if isinstance(t, (int,)) or type(t).__name__.startswith("int"):
        return w.names[int(t)]
    if isinstance(t, (list, tuple)):
        return [named(w, x) for x in t]
    if isinstance(t, dict):
        return sorted((str(named(w, k)), named(w, v)) for k, v in t.items())
    return t


def world_view(life_dir):
    w, qs = CV.convert_life(life_dir)
    n_mom = sum(len(cat["heard"]) for cat in w.categories)
    names = sorted(map(str, w.names))
    first = sorted((str(n), int(c)) for n, c in zip(w.names, w.cats))
    lines = [tuple(map(str, named(w, toks))) for cat in w.categories for kind, toks, _ in cat["heard"] if kind == "conv line"]
    sents = [sorted(Counter(tuple(map(str, named(w, toks))) for kind, toks, _ in cat["heard"]
                            if kind == "conv sentence").items()) for cat in w.categories]
    qv = [json.dumps({"id": q.id, "format": q.format, "when": q.when, "slot": q.slot,
                      "question": named(w, list(q.question)), "blank_at": q.blank_at,
                      "target": named(w, q.target) if q.target is not None else None,
                      "moments": [(p, k, named(w, list(t))) for p, k, t in q.moments],
                      "cands": [(k, named(w, t) if not (isinstance(t, tuple) and t and t[0] == "moment") else list(t))
                                for k, t in q.cands],
                      "options": [(lab, named(w, st)) for lab, st in q.options]}, ensure_ascii=False, sort_keys=True,
                     default=str) for q in qs]
    return dict(moments=n_mom, names=names, first=first, lines=lines, sents=sents, queries=qv)


def main():
    ok = {}
    head0, dirty0 = shared_state()
    print(f"=== shuffle-edition format check (dev1000, 2 lives; format only, no body learns) ===\n"
          f"shared HEAD {head0[:12]}, clean before: {dirty0 == ''}")
    # P1
    if os.path.exists(SHUF):
        shutil.rmtree(SHUF)
    os.makedirs(LOCAL, exist_ok=True)
    b = subprocess.run([sys.executable, "-m", "exam.shuffle", "--edition", SRC, "--out", SHUF, "--lives", "10"],
                       cwd=SHARED, env=ENV, capture_output=True, text=True)
    got, want = stats_lines(b.stdout), stats_lines(open(RECORD, encoding="utf-8").read())
    lives = sorted(got)
    ok["P1"] = b.returncode == 0 and lives == ["life_000", "life_001"] and all(got[l] == want.get(l) for l in lives)
    print(f"P1 build: exit {b.returncode}; " + "; ".join(f"{l} {got[l]} record {want.get(l)}" for l in lives)
          + f" -> {ok['P1']}")
    # P2
    try:
        m, lv = RD.check_edition(SHUF)
        edition_ok = lv == lives
    except SystemExit as e:
        m, edition_ok = json.load(open(os.path.join(SHUF, "manifest.json"))), False
        print(f"   check_edition: {e}")
    m0 = json.load(open(os.path.join(SRC, "manifest.json")))
    same_files = all(sha(os.path.join(SRC, r)) == sha(os.path.join(SHUF, r))
                     for l in lives for r in (f"lives/{l}/items.jsonl", f"keys/{l}.jsonl"))
    diff_expo = all(sha(os.path.join(SRC, f"lives/{l}/exposure.jsonl")) != sha(os.path.join(SHUF, f"lives/{l}/exposure.jsonl"))
                    for l in lives)
    src_ok = m.get("shuffle", {}).get("source_manifest_sha256") == sha(os.path.join(SRC, "manifest.json"))
    ok["P2"] = edition_ok and m.get("label") == m0.get("label") and src_ok and same_files and diff_expo
    print(f"P2 runner's edition check {edition_ok}; label {m.get('label')} (source {m0.get('label')}); source manifest "
          f"sha256 recorded {src_ok}; items/keys identical {same_files}; exposure differs {diff_expo} -> {ok['P2']}")
    # P3
    p3 = True
    for l in lives:
        a, s = world_view(os.path.join(SRC, "lives", l)), world_view(os.path.join(SHUF, "lives", l))
        eq = {k: a[k] == s[k] for k in a}
        p3 &= all(eq.values())
        print(f"P3 {l}: moments {a['moments']} / {s['moments']}; elements {len(a['names'])} / {len(s['names'])}; "
              f"queries {len(a['queries'])} / {len(s['queries'])}; equal: " + ", ".join(f"{k} {v}" for k, v in eq.items()))
    ok["P3"] = p3
    print(f"P3 -> {p3}")
    # P4
    p4 = True
    ans = {}
    for tag, ed in (("source", SRC), ("shuffle", SHUF)):
        ans[tag] = os.path.join(LOCAL, f"shuffle_check_answers_{tag}")
        r = subprocess.run([sys.executable, os.path.join(HERE, "check_conv.py"), ed, ans[tag]], cwd=HERE, env=ENV,
                           capture_output=True, text=True)
        last = [x for x in r.stdout.strip().split("\n") if x.startswith("ALL CHECKS PASS")]
        good = r.returncode == 0 and last == ["ALL CHECKS PASS: True"]
        p4 &= good
        print(f"P4 check_conv.py on the {tag} edition: exit {r.returncode}, {last[-1] if last else 'no verdict line'}")
        for x in r.stdout.strip().split("\n")[1:]:
            print("   " + x)
        if r.returncode:
            print(r.stderr[-2000:])
    ok["P4"] = p4
    print(f"P4 -> {p4}")
    # P5
    g = subprocess.run([sys.executable, "-m", "exam.grade", "--edition", SRC, "--answers",
                        f"dami={os.path.join(ans['source'], 'oracle')}", "--shuffle-edition", SHUF, "--shuffle",
                        f"dami={os.path.join(ans['shuffle'], 'oracle')}", "--out", os.path.join(LOCAL, "shuffle_grade.json")],
                       cwd=SHARED, env=ENV, capture_output=True, text=True)
    block = [x for x in g.stdout.split("\n") if "on the shuffle edition" in x]
    ok["P5"] = g.returncode == 0 and any(x.startswith("== dami") for x in block)
    print(f"P5 grader --shuffle: exit {g.returncode}; shuffle-edition block lines: {block} -> {ok['P5']}")
    if g.returncode:
        print(g.stderr[-2000:])
    # P6
    head1, dirty1 = shared_state()
    ok["P6"] = head1 == head0 and dirty1 == "" and dirty0 == ""
    print(f"P6 shared HEAD {head1[:12]} (before {head0[:12]}), clean after: {dirty1 == ''} -> {ok['P6']}")
    print(f"PASS: {all(ok.values())} ({', '.join(f'{k} {v}' for k, v in ok.items())})")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
