"""D49_DESIGN.md 4 (T2 candidate, 2026-11-01; read only: the world generator's heard moments, no body, no life): does any
current world tell a story where a container falls -- a multi-cell ("until") move in a world whose stories also bind
things by a relation particle? Per world and seed: the particles heard (with counts), the longest move (cells, from a
moment's departure to its arrival), and the number of stories with both a move of 2+ cells and a particle outside the four
every story world uses (ga, go, eseo, eodi).
    python3 look_d49_fallbox.py > look_d49_fallbox.out"""
from collections import Counter

from integrated import build_world

WORLDS = ["ascii-grav", "ascii-contain", "ascii-sp"]
SEEDS = (0, 1, 2)
PLAIN = {"ga", "go", "eseo", "eodi"}


def main():
    print("=== falling-container stories in the current worlds (world records only) ===")
    for wn in WORLDS:
        for sd in SEEDS:
            w = build_world(wn, sd)
            kp = list(w.kinds).index("particle")
            parts, longest, both = Counter(), 0, 0
            for cat in w.categories:
                for item in cat["heard"]:
                    toks = item[1]
                    ps = {w.names[t] for t in toks if w.kind_of[t] == kp}
                    parts.update(ps)
                    fr = [w.pos_of[t] for t in toks if t in w.pos_of and w.role_of.get(t) == "from"]
                    to = [w.pos_of[t] for t in toks if t in w.pos_of and w.role_of.get(t) == "to"]
                    if len(fr) == 1 and len(to) == 1:
                        n = max(abs(to[0][0] - fr[0][0]), abs(to[0][1] - fr[0][1]))
                        longest = max(longest, n)
                        both += int(n >= 2 and bool(ps - PLAIN))
            print(f"  {wn} seed {sd}: particles {dict(sorted(parts.items()))}; longest move {longest} cells; "
                  f"stories with a 2+ cell move and a relation particle: {both}")
    print("exit 0")


if __name__ == "__main__":
    main()
