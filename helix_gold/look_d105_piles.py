"""D105 first check (D49_DESIGN.md 5 and 7; 2026-11-01, written before it ran; read only: the world generator's heard
moments, no body, no learning, no life -- it decides only whether D105 stays the design's second candidate).

The books gather, per motion word, the moves (arrival - departure) seen at many cells into one origin and keep the peak.
Here the same pile is built straight from the world's heard moments, per world (seeds 0-2): for every moment holding one
departure and one arrival position token, the move = to - from, grouped by the moment's motion word (or "(no word)" for a
verbless move, as the bell world's) and by the room's turn (the "flipped" value: False / True, or the "@frame" world's
quarter turns 1-3).
Printed per world and word: the distinct moves with counts, overall and per room turn, and the pile's shape:
  point   one move only;
  mirror  two moves d and -d (a room that turns every move -- the context book's job);
  turned  moves that are quarter turns or mirrorings of one another (the room's frame);
  line    moves along one direction, of different lengths ("until" -- the gravity part's reading);
  other   anything else (listed).
Reading (fixed here): D105 stays the second candidate if any world shows a shape other than "point" that a single
peak cannot hold; it is put off (to finer worlds / 3D + t) if every pile is a point, or only mirrors that the context
book already holds.
    python3 look_d105_piles.py > look_d105_piles.out"""
from collections import Counter, defaultdict

from integrated import build_world

WORLDS = ["ascii", "ascii-frame", "ascii-grav", "ascii-contain", "ascii-sp", "ascii-d72next"]
SEEDS = (0, 1, 2)


def turns(d):
    x, y = d
    return {(x, y), (-y, x), (-x, -y), (y, -x), (x, -y), (-x, y), (-y, -x), (y, x)}


def shape(moves):
    ms = [m for m in moves if m != (0, 0)]
    if len(ms) <= 1:
        return "point"
    if len(ms) == 2 and ms[0] == (-ms[1][0], -ms[1][1]):
        return "mirror"
    if all(m in turns(ms[0]) for m in ms):
        return "turned"
    g = ms[0]
    if all(g[0] * m[1] - g[1] * m[0] == 0 and g[0] * m[0] + g[1] * m[1] > 0 for m in ms):
        return "line"
    return "other"


def main():
    print("=== D105 first check: the piles of moves per word (world records only) ===")
    stays = False
    for wn in WORLDS:
        pile = defaultdict(Counter)
        by_turn = defaultdict(lambda: defaultdict(Counter))
        names = {}
        for sd in SEEDS:
            w = build_world(wn, sd)
            for c, cat in enumerate(w.categories):
                turn = cat.get("flipped", False)
                for item in cat["heard"]:
                    toks = item[1]
                    fr = [w.pos_of[t] for t in toks if t in w.pos_of and w.role_of.get(t) == "from"]
                    to = [w.pos_of[t] for t in toks if t in w.pos_of and w.role_of.get(t) == "to"]
                    vs = [t for t in toks if t in w.verb_of]
                    if len(fr) != 1 or len(to) != 1 or len(vs) > 1:
                        continue
                    key = w.verb_of[vs[0]] if vs else "(no word)"
                    if vs:
                        names[key] = w.names[vs[0]] if hasattr(w, "names") else str(key)
                    d = (to[0][0] - fr[0][0], to[0][1] - fr[0][1])
                    pile[key][d] += 1
                    by_turn[key][turn][d] += 1
        print(f"--- {wn} (seeds {SEEDS[0]}-{SEEDS[-1]})")
        for key in sorted(pile, key=str):
            moves = sorted(pile[key])
            sh = shape(moves)
            stays |= sh not in ("point", "mirror")
            per = "; ".join(f"turn {t}: " + ", ".join(f"{m}x{n}" for m, n in sorted(cnt.items()))
                            for t, cnt in sorted(by_turn[key].items(), key=lambda kv: str(kv[0])))
            print(f"  word {names.get(key, key)}: {len(moves)} distinct moves, shape {sh} | {per}")
    print(f"READING: D105 {'stays the second candidate' if stays else 'is put off (every pile a point or a mirror)'}")
    print("exit 0")


if __name__ == "__main__":
    main()
