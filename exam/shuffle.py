"""The shuffle-control edition (STAGE1 common pass condition (c) "the shuffled-answer control collapses"; exam_spec/GENERATOR.md
11; user decision 2026-10-25 "추천대로 진행해줘.", Voyager ledger Q24; the method is New Horizons' L61 shuffle edition, rewritten
here for the shared side).

An edition (lives/life_XXX/{exposure,items}.jsonl, keys/, manifest.json) -> its shuffle edition: in every life and every
session, the sentences of the exposure moments are permuted among that session's moments; the scenes, the session / story /
moment numbers, the items and the keys stay as they are. The pairing of words with the world is broken, so a body cannot learn
what words mean from it; a body (or baseline) that still passes a judged line on the shuffle edition answers that line without
the word-world pairing.
What it cannot break (the method's limits, reported): the order inside a sentence (particle items), and items answerable from
the item alone (solidity -- baseline S, report-only since GENERATOR 10).
The permutation's seed: SHA-256 of (the edition manifest's seed_sha256, the life, the session, TAG) -- fixed before any answer,
nothing to choose. Only the first --lives lives are written (10 per body by default); the keys of those lives are copied.
    python3 -m exam.shuffle --edition DIR --out DIR [--lives 10]"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np

TAG = "shared-shuffle-v1"


def rng_for(seed_sha, life, session):
    h = hashlib.sha256(f"{seed_sha}|{life}|{session}|{TAG}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def shuffle_rows(rows, seed_sha, life):
    """the shuffled exposure rows of one life and (moments, moments whose sentence changed)."""
    rows = [dict(r) for r in rows]
    by_s = {}
    for i, r in enumerate(rows):
        if r.get("sentence"):
            by_s.setdefault(r["session"], []).append(i)
    moved = 0
    for s, idx in sorted(by_s.items()):
        perm = rng_for(seed_sha, life, s).permutation(len(idx))
        sents = [rows[i]["sentence"] for i in idx]
        for k, i in enumerate(idx):
            new = sents[int(perm[k])]
            moved += new != rows[i]["sentence"]
            rows[i]["sentence"] = new
    return rows, (sum(len(v) for v in by_s.values()), moved)


def build(edition, out, n_lives=10):
    man = json.load(open(os.path.join(edition, "manifest.json"), encoding="utf-8"))
    seed_sha = man["seed_sha256"]
    lives = sorted(d for d in os.listdir(os.path.join(edition, "lives")) if d.startswith("life_"))[:n_lives]
    files, stats = {}, {}
    for life in lives:
        rows = [json.loads(l) for l in open(os.path.join(edition, "lives", life, "exposure.jsonl"), encoding="utf-8")]
        rows, stats[life] = shuffle_rows(rows, seed_sha, life)
        os.makedirs(os.path.join(out, "lives", life), exist_ok=True)
        os.makedirs(os.path.join(out, "keys"), exist_ok=True)
        with open(os.path.join(out, "lives", life, "exposure.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for rel in (os.path.join("lives", life, "items.jsonl"), os.path.join("keys", f"{life}.jsonl")):
            shutil.copyfile(os.path.join(edition, rel), os.path.join(out, rel))
        for rel in (f"lives/{life}/exposure.jsonl", f"lives/{life}/items.jsonl", f"keys/{life}.jsonl"):
            files[rel] = hashlib.sha256(open(os.path.join(out, rel), "rb").read()).hexdigest()
    src = hashlib.sha256(open(os.path.join(edition, "manifest.json"), "rb").read()).hexdigest()
    man = dict(man, lives=len(lives), files_sha256=files,
               shuffle={"tag": TAG, "source_manifest_sha256": src,
                        "method": "exposure sentences permuted among the moments of each session; scenes, numbers, "
                                  "items and keys unchanged"})
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--edition", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lives", type=int, default=10)
    a = ap.parse_args()
    for life, (n, m) in build(a.edition, a.out, a.lives).items():
        print(f"{life}: moments {n}, sentence changed {m}")
