"""D93 element memory check (2026-10-27, CLAUDE.md 실-8 2 -- before any learning experiment in the relation world; written
before it is run): every new element of D72 subject 5 is recalled from memory and recognised -- the nearest element to
the recalled features is the element itself (data_ascii.element_check's rule: Module A's frozen decoder, the "where"
channel through its own linear decoder), reported by group: the eight things, the 81 cell words of the 3 x 3 x 3 space
(at / from / to), the 16 clock words ("tick" only), and every element. The learner is built as run_long.life() builds
it for the glyph-picture worlds (Learner3(w, seed, content=True, where="linear")). Gate (fixed here): every group's
share >= 0.99 in every seed, else the relation world does not start (memory stage) and the failing group is redesigned.
Also reported (information): the cell words' recalled coordinates -- the where memory's three axes (the correlation of
the recalled features with x, y and z, and the share of the 6 unit moves whose memory differences are told apart by
their nearest unit direction).
    python3 check_d93_elements.py [SEEDS=3]"""
import sys

import numpy as np
import torch

import data_ascii as A
import run_long as RL
from integrated import Learner3


def recall_ok(w, memory, seed, linear_pos):
    from run_seed_transfer import LATENT
    g = torch.Generator().manual_seed(10_000 + seed)
    Wd = torch.randn(LATENT, A.RAW_DIM, generator=g) / np.sqrt(LATENT)
    rec = torch.sigmoid(memory @ Wd).numpy()
    pi = np.array(sorted(w.pos_of))
    rec[pi] = 0.5
    rec[pi, :w.where_dims] = (0.5 + memory[pi] @ linear_pos).numpy()
    d = ((rec[:, None, :] - w.vecs[None, :, :]) ** 2).sum(-1)
    return d.argmin(1) == np.arange(w.V)


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ok_all = True
    for world in ("ascii-d72rel", "ascii-d72tick"):
        for sd in range(n_seeds):
            torch.manual_seed(sd)
            w = RL.build_world(world, sd)
            me = Learner3(w, sd, content=True, where="linear")
            ok = recall_ok(w, me.memory, sd, me.where_decoder)
            groups = {"things": list(w.d72_words), "cells3": list(w.pos3.values()), "all": list(range(w.V))}
            if w.rel_ticks:
                groups["clock"] = list(w.rel_ticks)
            res = {g: float(ok[np.array(ix)].mean()) for g, ix in groups.items()}
            ok_all &= all(v >= 0.99 for v in res.values())
            # the where memory's axes for the 3D cells: memory differences of the six unit moves (at-cells)
            m = me.memory
            at = {c3: tk for (r, c3), tk in w.pos3.items() if r == "at"}
            dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            mean_d = {d: torch.stack([m[at[tuple(a + b for a, b in zip(c, d))]] - m[at[c]] for c in at
                                      if all(-1 <= a + b <= 1 for a, b in zip(c, d))]).mean(0) for d in dirs}
            told = []
            for d in dirs:
                for c in at:
                    q = tuple(a + b for a, b in zip(c, d))
                    if all(-1 <= v <= 1 for v in q):
                        diff = m[at[q]] - m[at[c]]
                        best = max(dirs, key=lambda e: float(torch.cosine_similarity(diff, mean_d[e], dim=0)))
                        told.append(best == d)
            print(f"{world} seed {sd}: " + " ".join(f"{g} {v:.3f}" for g, v in res.items()) +
                  f" | unit moves told apart {np.mean(told):.3f} ({len(told)})")
    print("GATE", "PASS" if ok_all else "FAIL")
