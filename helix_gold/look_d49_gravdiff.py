"""check_d49_dev.out K2 follow-up (2026-11-02; descriptive only -- no decision hangs on it, it names what that check only
counted): in the @grav world (seeds 0-2, the same stub inputs: the heard sentences room by room in the life's phase order,
no life, no body learning), after which sessions and for which motion words the full device's until_of differs from the
given +grav part's, with both readings and the votes at that session (the device's approval votes; the part's binary
votes: once / until over the stories where exactly one of its two readings lands).
    python3 look_d49_gravdiff.py > look_d49_gravdiff.out"""
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

import distev as DV
import integrated as I
import run_schema as RS
import worldmodel as WM


def binary_votes(wm, v):
    """the given part's votes for word v at this record (re-counted the way learn_until counts them)."""
    log, d = wm.learner.order_log, [0, 0]
    for sent in log:
        if wm.go_tok not in sent or wm.kind_of[sent[-1]] != wm.k_to:
            continue
        vs = [x for x in sent if wm.kind_of[x] == wm.k_verb]
        if vs != [v]:
            continue
        rooms = {int(wm.place[x]) for x in sent if wm.place[x] >= 0}
        got = {}
        for f in ("once", "until"):
            wm._until_force = f
            res = wm.track_state(list(sent[:-1]), rooms)
            got[f] = res is not None and wm.land(res[0]) == sent[-1]
        wm._until_force = None
        if got["once"] != got["until"]:
            d[int(got["until"])] += 1
    return d


def main():
    print("=== @grav: where the full device's until table differs from the given part's (stub inputs) ===")
    for sd in (0, 1, 2):
        w = I.build_world("ascii-grav", sd)
        torch.manual_seed(sd)
        me = I.Learner3(w, sd, content=True, where="linear")
        me.keep_order, me.order_log = True, []
        gv, fv = WM.WorldBooks(me), DV.install(WM.WorldBooks(me), "full")
        for wm in (gv, fv):
            wm.bind, wm.track, wm.grav = True, True, True
        rng = np.random.default_rng(70_000 + sd)
        order = [int(c) for phase in w.phases for c in rng.permutation(phase)]
        sessions = [order[i:i + RS.PER_SESSION] for i in range(0, len(order), RS.PER_SESSION)]
        for si, cs in enumerate(sessions, 1):
            sents = [list(s) for c in cs for _, s, _ in w.categories[c]["heard"]]
            me.chunks.observe(sents, "world")
            me.order_log.extend(sents)
            for wm in (gv, fv):
                wm.refresh()
                wm.learn_particles()
                wm.relation_particles()
                wm.learn_until()
            for v in w.verbs:
                v = int(v)
                g, f = gv.until_of.get(v, False), fv.until_of.get(v, False)
                if g != f:
                    top = sorted(((n, r) for r, n in fv.move_votes.get(v, {}).items() if n), reverse=True)[:3]
                    print(f"  seed {sd} after session {si:2d}: {w.names[v]:7s} given {'until' if g else 'once':5s} "
                          f"(votes once/until {binary_votes(gv, v)}) | device {fv.move_of.get(v, 'once'):22s} votes {top}")
    print("exit 0")


if __name__ == "__main__":
    main()
