"""Sealed exam v2 grading day (written 11-02 while Dami's v2 answers were still being made; nothing here runs before all
three models' answers are in -- the user's rule for v1, kept for v2: the keys and the seed phrase stay sealed outside the
repositories until then, and are published together). The form is grade_v1.py's, with three changes:
  - the shuffle edition (common condition (c), shared exam/v2_shuffle) is regenerated and graded too (the shared grader's
    --shuffle-edition / --shuffle: a verdict line "collapses" when the shuffle answers' Wilson upper bound < the line);
  - the answer sets are checked BEFORE the keys are copied into the shared repository (v1 copied first): a missing or
    malformed set stops the script while the keys are still sealed;
  - the sibling sets are given on the command line as unzipped folders (NAME=DIR for the main edition, NAME=DIR with
    --shuffle-set for the shuffle edition), since where Ara and Sia put their v2 answers is theirs to decide (shared
    exam/v2/README.md: "답 파일은 자기 저장소에 올리고"); grading day fetches and unzips them into the scratchpad first.
The phrase is given on the command line at grading time only -- never written in this file, its outputs, or any commit
before the grading commit (RESULTS.md publishes it, as v1's did). Each step must pass before the next:
  1. the phrase and both editions: sha256(str(seed_of(phrase))) == both manifests' seed_sha256 (the generator's rule,
     exam/edition.py -- grade_v1 lesson); the generator's code (15 files) has both manifests' code hashes; the edition
     regenerated from the phrase (exam.edition, scratch folder) has every file hash of exam/v2/manifest.json (90 files:
     lives 60 + keys 30), and the shuffle edition rebuilt from that regenerated edition (exam.shuffle --lives 10) has every
     file hash of exam/v2_shuffle/manifest.json (30 files) and names exam/v2/manifest.json's sha256 as its source;
  2. the answer sets: Dami (exam_day_v2/main/answers, exam_day_v2/shuffle/answers), the siblings' sets from the command
     line, the seven simple baselines (M C N B L T S -- S added for v2) and the four learned ones (P V MLP TF) -- 30 files
     on the main edition and 10 on the shuffle edition each; for the models, every life's (id, after_session) rows are
     compared with what the edition asks (each item at each of its sessions: "every" -> 0..15, "after_session_k" -> k,
     "end" -> 15; checked 11-02 against Dami's run records: life_011 asks 8,816 rows = runs/life_011.json "due") and the
     missing / extra / duplicated rows are reported (the grader counts a missing answer as wrong; an incomplete set stops
     the script unless --allow-missing names it);
  3. the sealed keys: every scratchpad/sealed_keys_v2/{v2,v2_shuffle}/keys/life_XXX.jsonl has its manifest's sha256 (and
     the shuffle keys equal the first 10 main keys byte for byte, shared exam/v2/README.md) -> copied into shared
     exam/v2/keys/ and exam/v2_shuffle/keys/ (the publication; committed by hand after this script);
  4. python3 -m exam.grade on all main sets + all shuffle sets (report-only list exam_spec/report_only.json) ->
     OUT/grade.txt, OUT/grade.json;
  5. the tables -> OUT/score_table.md (per criterion line, accuracy and pass per answer set -- grade_v1's form) and
     OUT/shuffle_table.md (per criterion line, the shuffle answers' accuracy / upper bound and whether the line collapsed,
     and per criterion whether (c) holds).
    python3 grade_v2.py --phrase "..." --out OUT_DIR --set ara_whole=DIR --set sia=DIR ... \
        --shuffle-set ara_whole=DIR --shuffle-set sia=DIR ... [--skip-regen] [--allow-missing NAME ...]
    python3 grade_v2.py --sets-only [--set ...] [--shuffle-set ...]   # step 2 alone (no phrase, no keys; incomplete sets
                                                                      # are reported, not stopped on)"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

SP = "/tmp/claude-0/-home-user/23cc98b2-a804-5343-bef4-6479ad5f8346/scratchpad"
SHARED = "/home/user/shared-curriculum"
V = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(V, "exam_day_v2")
EDS = {"main": os.path.join(SHARED, "exam", "v2"), "shuffle": os.path.join(SHARED, "exam", "v2_shuffle")}
SEALED = {"main": os.path.join(SP, "sealed_keys_v2", "v2", "keys"),
          "shuffle": os.path.join(SP, "sealed_keys_v2", "v2_shuffle", "keys")}
N_LIVES = {"main": 30, "shuffle": 10}
SESSIONS = 16
SIMPLE, LEARNED = ("M", "C", "N", "B", "L", "T", "S"), ("P", "V", "MLP", "TF")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def step(msg):
    print(f"\n### {msg}", flush=True)


def due_rows(ed, life):
    """(id, after_session) every row the edition asks of a life."""
    out = set()
    for line in open(os.path.join(ed, "lives", life, "items.jsonl"), encoding="utf-8"):
        it = json.loads(line)
        w = it["when"]
        ss = (range(SESSIONS) if w == "every" else [int(w.rsplit("_", 1)[1])] if w.startswith("after_session_")
              else [SESSIONS - 1])
        out.update((it["id"], s) for s in ss)
    return out


def answer_sets(extra_main, extra_shuffle):
    """{edition: {name: dir}} -- Dami, the siblings (command line), the simple and learned baselines."""
    main = {"dami": os.path.join(WORK, "main", "answers")}
    shuf = {"dami": os.path.join(WORK, "shuffle", "answers")}
    for spec in extra_main:
        n, d = spec.split("=", 1)
        main[n] = os.path.abspath(d)
    for spec in extra_shuffle:
        n, d = spec.split("=", 1)
        shuf[n] = os.path.abspath(d)
    for part, sets in (("main", main), ("shuffle", shuf)):
        sets.update({b: os.path.join(WORK, f"baselines_{part}", b) for b in SIMPLE})
        sets.update({b: os.path.join(WORK, f"learned_{part}", b) for b in LEARNED})
    return {"main": main, "shuffle": shuf}


def check_sets(sets, models, strict, allow_missing):
    """step 2: file counts for every set, row checks for the models. Returns the list of problems."""
    problems = []
    for part, by_name in sets.items():
        ed = EDS[part]
        lives = sorted(os.listdir(os.path.join(ed, "lives")))
        assert len(lives) == N_LIVES[part], (part, len(lives))
        due = {lf: due_rows(ed, lf) for lf in lives}
        asked = sum(map(len, due.values()))
        print(f"[{part}] {len(lives)} lives, rows asked {asked}")
        for name, d in by_name.items():
            files = sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(d, "life_*.jsonl")))
            if files != lives[:len(files)] or len(files) != len(lives):
                problems.append(f"{part}/{name}: {len(files)} of {len(lives)} files")
            if name not in models:
                print(f"  {name}: {len(files)}/{len(lives)} files")
                continue
            miss = extra = dup = 0
            for lf in files:
                rows = [(r["id"], int(r["after_session"])) for r in map(json.loads, open(os.path.join(d, f"{lf}.jsonl")))]
                got = set(rows)
                dup += len(rows) - len(got)
                miss += len(due[lf] - got)
                extra += len(got - due[lf])
            print(f"  {name}: {len(files)}/{len(lives)} files; in those, missing {miss}, extra {extra}, duplicated {dup}")
            if (miss and name not in allow_missing) or extra or dup:
                problems.append(f"{part}/{name}: missing {miss}, extra {extra}, duplicated {dup}")
    for p in problems:
        print(("PROBLEM " if strict else "not yet: ") + p)
    return problems


def score_table(g, names):
    """grade_v1's table: per criterion, PASS per answer set, then each verdict line's accuracy (or ratio) with a check mark
    when it passes its line."""
    lines = ["| 기준 | 줄 | " + " | ".join(names) + " |", "|" + "---|" * (2 + len(names))]
    for c in range(10):
        c_ = str(c)
        lines.append(f"| **C{c}** | **통과** | " + " | ".join("**통과**" if g[n]["passed"][c_] else "–" for n in names) + " |")
        for k, d in g[names[0]]["verdicts"][c_].items():
            if not isinstance(d, dict) or k.endswith("(reported)"):
                continue
            cells = []
            for n in names:
                x = g[n]["verdicts"][c_][k]
                v = x.get("acc", x.get("ratio"))
                cells.append(("–" if v is None or v != v else f"{v:.3f}") + (" ✓" if x.get("pass") else ""))
            th = d.get("line")
            lines.append(f"| C{c} | {k}{f' (선 {th})' if th is not None else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def shuffle_table(g, names):
    """per criterion: whether (c) holds per answer set, then each line's shuffle accuracy / Wilson upper bound with a mark
    when the line collapsed (upper < line)."""
    lines = ["| 기준 | 줄 | " + " | ".join(names) + " |", "|" + "---|" * (2 + len(names))]
    first = g[names[0]]["shuffle"]
    for c in sorted(first, key=int):
        lines.append(f"| **C{c}** | **(다) 성립** | " + " | ".join("**성립**" if g[n]["shuffle"][c]["(c) holds"] else "–"
                                                                 for n in names) + " |")
        for k, x0 in first[c]["lines"].items():
            cells = []
            for n in names:
                x = g[n]["shuffle"][c]["lines"].get(k)
                cells.append("–" if x is None else f"{x['acc']:.3f} / {x['upper']:.3f}" + (" ↓" if x["collapsed"] else ""))
            lines.append(f"| C{c} | {k} (선 {x0['line']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n칸 = 셔플 답의 정확도 / 윌슨 위 끝, ↓ = 무너짐(위 끝 < 선).\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phrase")
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[], help="NAME=DIR, a sibling's unzipped main-edition answers")
    ap.add_argument("--shuffle-set", action="append", default=[], help="NAME=DIR, a sibling's shuffle-edition answers")
    ap.add_argument("--skip-regen", action="store_true")
    ap.add_argument("--allow-missing", nargs="*", default=[])
    ap.add_argument("--sets-only", action="store_true")
    a = ap.parse_args()
    sets = answer_sets(a.set, a.shuffle_set)
    models = {"dami"} | {s.split("=", 1)[0] for s in a.set + a.shuffle_set}
    if a.sets_only:
        step("2 alone: the answer sets (no phrase, no keys)")
        check_sets(sets, models, strict=False, allow_missing=a.allow_missing)
        return
    if not (a.phrase and a.out):
        ap.error("--phrase and --out are needed (or --sets-only)")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    man = {p: json.load(open(os.path.join(EDS[p], "manifest.json"), encoding="utf-8")) for p in EDS}
    for p in EDS:
        assert man[p]["lives"] == N_LIVES[p] == len(os.listdir(os.path.join(EDS[p], "lives"))), p

    step("1. the phrase and both editions")
    sys.path.insert(0, SHARED)
    from exam.common import seed_of                 # the generator's own: the phrase -> an int seed, whose decimal text
    seed_sha = hashlib.sha256(str(seed_of(a.phrase)).encode()).hexdigest()   # the manifests hash
    ok_seed = all(seed_sha == man[p]["seed_sha256"] for p in EDS)
    print(f"sha256(str(seed_of(phrase))) == seed_sha256 of both manifests (exam/edition.py's rule): {ok_seed}")
    code_ok = {}
    for p in EDS:
        for k, v in man[p]["code_sha256"].items():
            f = os.path.join(SHARED, "exam_spec", k) if k == "closed_words.json" else os.path.join(SHARED, "exam", k)
            code_ok[(p, k)] = sha(f) == v
    print(f"generator code unchanged since the opening: {all(code_ok.values())} ({sum(code_ok.values())}/{len(code_ok)})")
    src_ok = man["shuffle"]["shuffle"]["source_manifest_sha256"] == sha(os.path.join(EDS["main"], "manifest.json"))
    print(f"the shuffle edition names exam/v2/manifest.json as its source: {src_ok}")
    if not (ok_seed and all(code_ok.values()) and src_ok):
        sys.exit("step 1 failed")
    if not a.skip_regen:
        tmp = tempfile.mkdtemp(prefix="regen_v2_", dir=SP)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-m", "exam.edition", "--phrase", a.phrase, "--lives", "30",
                        "--out", os.path.join(tmp, "v2")], cwd=SHARED, check=True, capture_output=True, env=env)
        subprocess.run([sys.executable, "-m", "exam.shuffle", "--edition", os.path.join(tmp, "v2"),
                        "--out", os.path.join(tmp, "v2_shuffle"), "--lives", "10"],
                       cwd=SHARED, check=True, capture_output=True, env=env)
        same = {}
        for p, sub in (("main", "v2"), ("shuffle", "v2_shuffle")):
            regen = json.load(open(os.path.join(tmp, sub, "manifest.json"), encoding="utf-8"))
            same[p] = regen["files_sha256"] == man[p]["files_sha256"]
            print(f"regenerated {sub} from the phrase: {len(regen['files_sha256'])} files, every hash equal: {same[p]}")
        shutil.rmtree(tmp)
        if not all(same.values()):
            sys.exit("step 1 failed: the phrase does not regenerate both editions")

    step("2. the answer sets (before any key leaves the seal)")
    if check_sets(sets, models, strict=True, allow_missing=a.allow_missing):
        sys.exit("step 2 failed (the keys stay sealed)")

    step("3. the sealed keys -> exam/v2/keys, exam/v2_shuffle/keys")
    lives = {p: sorted(os.listdir(os.path.join(EDS[p], "lives"))) for p in EDS}
    for p in EDS:
        bad = [lf for lf in lives[p]
               if sha(os.path.join(SEALED[p], f"{lf}.jsonl")) != man[p]["files_sha256"][f"keys/{lf}.jsonl"]]
        print(f"[{p}] sealed key files matching the manifest: {len(lives[p]) - len(bad)}/{len(lives[p])}")
        if bad:
            sys.exit(f"step 3 failed: {p} {bad}")
    same_keys = all(open(os.path.join(SEALED["shuffle"], f"{lf}.jsonl"), "rb").read()
                    == open(os.path.join(SEALED["main"], f"{lf}.jsonl"), "rb").read() for lf in lives["shuffle"])
    print(f"the shuffle keys equal the first 10 main keys byte for byte: {same_keys}")
    if not same_keys:
        sys.exit("step 3 failed: shuffle keys differ")
    for p in EDS:
        dst = os.path.join(EDS[p], "keys")
        os.makedirs(dst, exist_ok=True)
        for lf in lives[p]:
            shutil.copyfile(os.path.join(SEALED[p], f"{lf}.jsonl"), os.path.join(dst, f"{lf}.jsonl"))
        assert all(sha(os.path.join(dst, f"{lf}.jsonl")) == man[p]["files_sha256"][f"keys/{lf}.jsonl"] for lf in lives[p])
        print(f"copied into {os.path.relpath(dst, SHARED)} ({len(lives[p])} files, hashes checked)")

    step("4. the grader")
    cmd = ([sys.executable, "-m", "exam.grade", "--edition", "exam/v2", "--report-only", "exam_spec/report_only.json",
            "--out", os.path.join(out, "grade.json"), "--answers"] + [f"{n}={d}" for n, d in sets["main"].items()]
           + ["--shuffle-edition", "exam/v2_shuffle", "--shuffle"] + [f"{n}={d}" for n, d in sets["shuffle"].items()])
    res = subprocess.run(cmd, cwd=SHARED, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    open(os.path.join(out, "grade.txt"), "w").write(res.stdout + res.stderr)
    print(f"grader exit {res.returncode}; report OUT/grade.txt ({len(res.stdout.splitlines())} lines)")
    if res.returncode != 0:
        sys.exit("step 4 failed:\n" + res.stderr[-2000:])

    step("5. the tables")
    g = json.load(open(os.path.join(out, "grade.json"), encoding="utf-8"))
    text = score_table(g, list(sets["main"]))
    open(os.path.join(out, "score_table.md"), "w").write(text)
    print(text)
    stext = shuffle_table(g, list(sets["shuffle"]))
    open(os.path.join(out, "shuffle_table.md"), "w").write(stext)
    print(stext)
    print("exit 0")


if __name__ == "__main__":
    main()
