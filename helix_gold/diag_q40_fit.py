"""Q40 S0 addendum (EXAM_PARTS_DESIGN.md 8-8, read only; 2026-11-03): would Dami's motion parts fit the exam world's events
even with perfect tags? The development edition only (exam_dev/dev1000, gen-v2, 2 lives -- never training material, no
item answer read: only the exposure's sentences and scenes, and the items' sentences for the tag check).
Two checks, both on the adapter's first design (8-1 / 8-2), neither choosing anything:
  (1) TAGS (8-7 format): the public-grammar reader (closed-v1 list -> number / particle; open words by position: Korean-like
      = the last word is the verb unless closed, English-like = the second word of a sentence not starting "there" is the
      verb; the rest names) on every exposure and item sentence: words left without a kind, sentences whose verb slot holds
      a closed word, sentences mixing the two scripts.
  (2) FIT: from each exposure sentence and the scene before it (the story's previous moment), the things that moved
      (cell changed), appeared (no line before) or vanished (no line after) -- 8-2's perception. Per verb (the open word
      in the verb slot): the moved things' displacements (dx, dy). The world-model books (worldmodel.py refresh / book_move)
      learn ONE fixed move per entry from moments with one verb, one "from" and one "to"; the share of the verb's moves
      equal to its most common displacement is what a fixed-move book can predict at best (an upper bound: the books also
      need exactly one mover in the moment). Moves that land relative to another thing (beside its column, on top of it)
      are counted for contrast.
    PYTHONDONTWRITEBYTECODE=1 python3 diag_q40_fit.py > diag_q40_fit.out
"""
import collections
import json
import os
import re

EXAM = os.environ.get("VOY_EXAM", "/home/user/shared-curriculum")
DEV = os.path.join(EXAM, "exam_dev", "dev1000")
CLOSED = json.load(open(os.path.join(EXAM, "exam_spec", "closed_words.json"), encoding="utf-8"))


def closed_sets():
    num, other = set(), set()
    for e in CLOSED["numbers"]:
        for lang in ("ko", "en"):
            num.add(e[lang])
    for e in CLOSED["spatial"] + CLOSED["wh"]:
        for lang in ("ko", "en"):
            v = e[lang]
            other.update(v if isinstance(v, list) else [v])
    for p in CLOSED["ko_particles"]:
        other.update(v for k, v in p.items() if k != "role")
    for f in CLOSED["en_function"]:
        other.update(f.get("forms", [f.get("form")]))
    for f in CLOSED["ko_function"]:
        other.add(f["form"])
    return num, other - num


NUM, CLOSED_OTHER = closed_sets()
WHEN_EN = {e["en"] for e in CLOSED["wh"] if e["slot"] == "when"}
LATIN = re.compile(r"^[a-z]+$")


def lang_of(sent):
    """English-like when any word is in Latin letters (people's names are Hangul in both languages -- seen in the data)."""
    return "en" if any(LATIN.match(x) for x in sent) else "ko"


def kinds(sent):
    """the public-grammar reader (8-1): one kind per word, or None for a word it cannot place."""
    lang = lang_of(sent)
    out = []
    for i, x in enumerate(sent):
        if x in NUM:
            out.append("number")
        elif x in CLOSED_OTHER:
            out.append("particle")
        elif lang == "ko":
            out.append("verb" if i == len(sent) - 1 else "name")
        else:                                       # a "when" question is "when" + the statement (exam/items.py ask)
            j = 1 if sent[0] in WHEN_EN else 0
            out.append("verb" if i == j + 1 and sent[j] != "there" else "name")
    return lang, out


def cells(scene):
    return {ln["id"]: tuple(ln["cells"][0]) for ln in scene["lines"]}


def main():
    lives = sorted(os.listdir(os.path.join(DEV, "lives")))
    tag = collections.Counter()
    verb_closed, mixed_ko, verb_unknown = [], [], []
    moves = collections.defaultdict(collections.Counter)    # verb -> Counter((dx, dy))
    n_moved = collections.defaultdict(collections.Counter)  # verb -> Counter(number of moved things in the sentence)
    rel = collections.defaultdict(collections.Counter)      # verb -> Counter("beside" / "on top" / "other")
    app = collections.defaultdict(collections.Counter)      # verb -> Counter of (appeared, vanished) presence
    sent_lang = collections.Counter()
    for life in lives:
        expo = [json.loads(l) for l in open(os.path.join(DEV, "lives", life, "exposure.jsonl"), encoding="utf-8")]
        items = [json.loads(l) for l in open(os.path.join(DEV, "lives", life, "items.jsonl"), encoding="utf-8")]
        sents = [r["sentence"] for r in expo]
        for it in items:
            ctx = it["context"]
            sents += [m["sentence"] for m in ctx.get("moments", [])] + ctx.get("sentences", [])
            q = it["question"].get("sentence")
            if q:
                sents.append([x for x in q if x != "___"])
        expo_verbs = {r["sentence"][k] for r in expo for k, kk in enumerate(kinds(r["sentence"])[1]) if kk == "verb"}
        for s in sents[len(expo):]:
            ks = kinds(s)[1]
            if "verb" in ks and s[ks.index("verb")] not in expo_verbs:
                verb_unknown.append(s)
        for s in sents:
            lang, ks = kinds(s)
            sent_lang[lang] += 1
            tag.update(ks)
            if "verb" in ks and s[ks.index("verb")] in NUM | CLOSED_OTHER:
                verb_closed.append(s)
            if lang == "ko" and any(LATIN.match(x) for x in s):
                mixed_ko.append(s)
        prev = {}
        for r in expo:
            key = (r["session"], r["story"])
            after = cells(r["scene"])
            before = prev.get(key)
            prev[key] = after
            lang, ks = kinds(r["sentence"])
            if before is None or "verb" not in ks:
                continue
            v = r["sentence"][ks.index("verb")]
            moved = [t for t in after if t in before and after[t] != before[t]]
            n_moved[v][min(len(moved), 3)] += 1
            app[v][(any(t not in before for t in after), any(t not in after for t in before))] += 1
            occupied = {c for t, c in before.items()}
            for t in moved:
                (x0, y0), (x1, y1) = before[t], after[t]
                moves[v][(x1 - x0, y1 - y0)] += 1
                others = {c for u, c in before.items() if u != t}
                if (x1, y1 - 1) in others and y1 > 0:
                    rel[v]["on top of another thing"] += 1
                elif (x1 - 1, y1) in others or (x1 + 1, y1) in others:
                    rel[v]["beside another thing"] += 1
                else:
                    rel[v]["neither"] += 1
    print(f"== (1) tags over {sum(sent_lang.values())} sentences (exposure + item contexts + questions; languages {dict(sent_lang)})")
    print(f"   kinds given: {dict(tag)}; words left without a kind: {tag.get(None, 0)}")
    print(f"   verb slot holding a closed word: {len(verb_closed)}" + (f" e.g. {verb_closed[:3]}" if verb_closed else ""))
    print(f"   Korean-like sentences with a Latin word: {len(mixed_ko)}")
    print(f"   item sentences whose verb slot holds a word never read as a verb in the exposure: {len(verb_unknown)}"
          + (f" e.g. {verb_unknown[:3]}" if verb_unknown else ""))
    print("\n== (2) fit of a fixed-move book, per verb (exposure, the scene before = the story's previous moment)")
    tot_m = tot_top = 0
    for v in sorted(n_moved, key=lambda v_: -sum(n_moved[v_].values())):
        m = moves[v]
        n = sum(m.values())
        top = m.most_common(3)
        tot_m += n
        tot_top += top[0][1] if top else 0
        print(f"   {v:10s} sentences {sum(n_moved[v].values()):4d}; moved things per sentence {dict(sorted(n_moved[v].items()))}"
              f" (3 = 3 or more); (appeared, vanished) {dict(app[v])}")
        if top:
            print(f"   {'':10s} moves {n:4d}: distinct {len(m):3d}, most common {top[0][0]} {top[0][1] / n:.2f}"
                  f" (next {[(d, round(c / n, 2)) for d, c in top[1:]]}); landing {dict(rel[v])}")
        else:
            print(f"   {'':10s} no thing moved (only appeared / vanished)")
    print(f"   all verbs: a one-entry fixed-move book matches {tot_top} of {tot_m} moves ({tot_top / max(tot_m, 1):.2f})")


if __name__ == "__main__":
    main()
    os._exit(0)
