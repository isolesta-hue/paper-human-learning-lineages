"""D49 device (distev.py), first check on stub inputs (2026-11-02; D49_DESIGN.md 7.4; written and committed before it ran).
No life and no body learning: the world generator's heard sentences go straight into a fresh learner's whole-sentence
memory and ordered record, room by room in the life's phase order (PER_SESSION rooms = one "session"; rng 70_000 + seed;
no sentences held out) -- what a life's world model reads after hearing them; seconds to minutes. Worlds @grav, @contain,
@sp, seeds 0-2; the world model with the flags of the old check lives (check_grav.py, check_contain.py): +bind +track and
+grav (@grav) or +contain (@contain, @sp). Three world models on the same learner: worldmodel's own parts ("given"), the
device in mode "degen", the device in mode "full".
  K1 (degenerate = the given parts; PASS needs every comparison equal): after every session -- the same until_of,
     rel_effect, rel_parts, mover_particle and start_particle; after sessions 4, 8, 12 and 16 also on every heard story
     and every test item of the world (every test list): the same track_state result (None / ("count", n) / the same
     state tensor, torch.equal, and the same steps).
  K2 (the full device -- records only; what the design reads from it): after every session, the full device's tables
     against the given part's (the bool tables until_of / rel_effect; the reading and votes per word / particle); at the
     end, the test items whose landing cell (or count) differs between the two, per test list.
     Readings (fixed here, before it ran):
       (a) @contain / @sp: if the full device's bool tables equal the given part's after every session, and its extra
           relation readings only ever tie with the given ones (votes lead = none and rigid = follow, every particle,
           every session), T1 for +contain is decided by the code in these worlds (no story moves the subject after it is
           put in relation) -> no T1 lives for +contain in them; that test needs a world whose stories also move the
           subject (T2's generator) -- D49_DESIGN.md 4 and 8 change that way. If not, the T1 lives for +contain stay as
           drafted, and where they differ is listed.
       (b) @grav: if at the end the full device reads "falls" as until:edge+meet and every other motion word as once,
           the T1 lives for +grav stay as drafted (their question is the curve: how soon, against the given part); if
           not, the device or the design is fixed before any life (the winning reading and its votes are listed).
  K3 (the one new composition; forced readings; @sp seeds 0-2; PASS needs all): every heard "inside" story (particle
     ane) rolled with its motion word forced to until:edge+meet and its particle to follow -- the full device (carry on)
     must bring the contained thing to the container's end cell; the degenerate device (carry off) must leave it at its
     own start cell, as worldmodel's repeat loop does. No story of the current worlds needs this (look_d49_fallbox.out),
     so it is a code check only.
  Also printed: the time of one full vote at the end (given part / full device -- the device rolls 8 or 4 readings where
  the part rolls 2).
What it changes: K1 FAIL -> fix the device before anything else (the lives' T0 comes after v2 either way); K2 -> the
design lines above; K3 FAIL -> fix the composition.
    PYTHONDONTWRITEBYTECODE=1 python3 check_d49_dev.py > check_d49_dev.out"""
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch

import distev as DV
import integrated as I
import run_schema as RS
import worldmodel as WM

WORLDS = (("ascii-grav", "grav"), ("ascii-contain", "contain"), ("ascii-sp", "contain"))
SEEDS = (0, 1, 2)
ITEM_AT = (4, 8, 12, 16)


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a[0], str) or isinstance(b[0], str):
        return a == b
    return a[1] == b[1] and torch.equal(a[0], b[0])


def landing(wm, r):
    if r is None:
        return None
    if isinstance(r[0], str):
        return r
    return wm.land(r[0])


def items_of(w):
    """(list name, sentence) for every heard story (without its scene) and every test item."""
    out = []
    for c in w.categories:
        for _, s, _ in c["heard"]:
            if w.go in s:
                out.append(("heard", list(s[:-1])))
        for k, v in c.items():
            if k != "heard" and isinstance(v, list) and v and isinstance(v[0], tuple) and len(v[0]) == 3:
                out.extend((k, list(it[1])) for it in v if isinstance(it[1], (list, tuple)))
    return out


def rooms_of(wm, s):
    return {int(wm.place[x]) for x in s if wm.place[x] >= 0}


def tables(wm, part):
    wm.learn_particles()
    wm.relation_particles()
    if part == "grav":
        wm.learn_until()
    return (dict(wm.until_of), dict(wm.rel_effect), set(wm.rel_parts), wm.mover_particle, wm.start_particle)


def main():
    print("=== D49 device: first check on stub inputs (no life) ===")
    k1_ok, k3_ok, n_cmp = True, True, 0
    read_a, read_b = True, True
    for wn, part in WORLDS:
        for sd in SEEDS:
            w = I.build_world(wn, sd)
            torch.manual_seed(sd)
            me = I.Learner3(w, sd, content=True, where="linear")
            me.keep_order, me.order_log = True, []
            wms = {}
            for name, mode in (("given", None), ("degen", "degen"), ("full", "full")):
                wm = WM.WorldBooks(me)
                wm.bind, wm.track = True, True
                setattr(wm, part, True)
                wms[name] = DV.install(wm, mode) if mode else wm
            rng = np.random.default_rng(70_000 + sd)
            order = [int(c) for phase in w.phases for c in rng.permutation(phase)]
            sessions = [order[i:i + RS.PER_SESSION] for i in range(0, len(order), RS.PER_SESSION)]
            items = items_of(w)
            bad1, diff2, tie2, falls_line = [], [], [], []
            for si, cs in enumerate(sessions, 1):
                sents = [list(s) for c in cs for _, s, _ in w.categories[c]["heard"]]
                me.chunks.observe(sents, "world")
                me.order_log.extend(sents)
                for wm in wms.values():
                    wm.refresh()
                if si in ITEM_AT or si == len(sessions):    # every item first (the caches fill as in answering)
                    for k, s in items:
                        rs = {n: wm.track_state(s, rooms_of(wm, s)) for n, wm in wms.items()}
                        n_cmp += 1
                        if not same(rs["given"], rs["degen"]):
                            bad1.append((si, k, "track_state"))
                tg, td, tf = (tables(wms[n], part) for n in ("given", "degen", "full"))
                if tg != td:
                    bad1.append((si, "tables", [i for i in range(5) if tg[i] != td[i]]))
                if (tg[0], tg[1]) != (tf[0], tf[1]):
                    diff2.append(si)
                fv = wms["full"]
                for p, d in fv.rel_votes.items():
                    if d["lead"] != d["none"] or d["rigid"] != d["follow"]:
                        tie2.append((si, w.names[p], dict(d)))
                if part == "grav":
                    v0 = int(w.verbs[0])
                    falls_line.append(f"{si}:{fv.move_of.get(v0, 'once').replace('until:', 'u:')}"
                                      f"/{'until' if wms['given'].until_of.get(v0, False) else 'once'}")
            k1_ok &= not bad1
            print(f"--- {wn} seed {sd}: {len(sessions)} sessions, {len(items)} items")
            print(f"  K1 degen = given: {'equal' if not bad1 else 'DIFFERENT ' + str(bad1[:6])}")
            fv, gv = wms["full"], wms["given"]
            print(f"  K2 full device vs given: bool tables differ after sessions {diff2 if diff2 else 'none'}")
            if part == "grav":
                print(f"     falls per session (device / given): {' '.join(falls_line)}")
                for v in w.verbs:
                    d = fv.move_votes.get(int(v), {})
                    top = sorted(((n, r) for r, n in d.items() if n), reverse=True)[:4]
                    print(f"     {w.names[v]:7s} device {fv.move_of.get(int(v), 'once'):22s} given "
                          f"{'until' if gv.until_of.get(int(v), False) else 'once':5s} votes {top}")
                ok_b = fv.move_of.get(int(w.verbs[0])) == DV.GIVEN_UNTIL and \
                    all(fv.move_of.get(int(v), "once") == "once" for v in w.verbs[1:])
                read_b &= ok_b
            else:
                for p, d in sorted(fv.rel_votes.items(), key=lambda kv: w.names[kv[0]]):
                    print(f"     {w.names[p]:6s} device {fv.rel_read.get(p):7s} given "
                          f"{'carried' if gv.rel_effect.get(p) else 'not':7s} votes {dict(d)}")
                print(f"     extra readings tie with the given ones every session: "
                      f"{'yes' if not tie2 else 'NO ' + str(tie2[:4])}")
                read_a &= not diff2 and not tie2
            dl = {}
            for k, s in items:
                a = landing(gv, gv.track_state(s, rooms_of(gv, s)))
                b = landing(fv, fv.track_state(s, rooms_of(fv, s)))
                if a != b:
                    dl[k] = dl.get(k, 0) + 1
            print(f"     test items answered differently at the end: {dl if dl else 'none'}")
            for name, fn in (("vote until", "learn_until"), ("vote rel", "learn_rel")):
                if (fn == "learn_until") != (part == "grav"):
                    continue
                ts = []
                for wm in (gv, fv):
                    setattr(wm, "until_key" if fn == "learn_until" else "rel_key", None)
                    t0 = time.process_time()
                    getattr(wm, fn)()
                    ts.append(time.process_time() - t0)
                print(f"     time of one {name} at the end: given {ts[0]:.3f}s, full device {ts[1]:.3f}s")
            if wn == "ascii-sp":                    # K3: the composition, forced readings
                ane = [t for t in range(w.V) if w.names[t] == "ane"][0]
                n3, bad3 = 0, []
                for c in w.categories:
                    for kind, s, _ in c["heard"]:
                        if kind != "contain-heard" or ane not in s:
                            continue
                        ws = list(s[:-1])
                        a_, c_ = ws[-3], ws[0]
                        ws_c = ws[:-3] + [c_] + ws[-2:]
                        start_a = [x for x in ws if w.kind_of[x] == list(w.kinds).index("at")][1]
                        res = {}
                        for name in ("full", "degen"):
                            wm = wms[name]
                            wm.learn_particles()
                            wm.relation_particles()
                            wm._until_force, wm._rel_force = DV.GIVEN_UNTIL, "follow"
                            ra = wm.track_state(ws, rooms_of(wm, ws))
                            rc = wm.track_state(ws_c, rooms_of(wm, ws_c))
                            wm._until_force, wm._rel_force = None, None
                            res[name] = (landing(wm, ra), landing(wm, rc), wm.land(wm.mem[start_a] + wm.shift_at))
                        n3 += 1
                        fa, fc, _ = res["full"]
                        da, _, ds = res["degen"]
                        if not (fa is not None and fa == fc and da is not None and da == ds):
                            bad3.append((w.names[a_], w.names[c_], res))
                k3_ok &= n3 > 0 and not bad3
                print(f"  K3 forced until + follow on {n3} inside stories: "
                      f"{'full carries, degen leaves' if n3 and not bad3 else 'FAIL ' + str(bad3[:3])}")
    print(f"K1 (degen = given, {n_cmp} item comparisons + tables every session): {'PASS' if k1_ok else 'FAIL'}")
    print(f"K2 reading (a) @contain/@sp decided by the code: {read_a}; (b) @grav device picks the given readings at "
          f"the end: {read_b}")
    print(f"K3 (composition): {'PASS' if k3_ok else 'FAIL'}")
    print("exit 0" if k1_ok and k3_ok else "exit 1")
    sys.exit(0 if k1_ok and k3_ok else 1)


if __name__ == "__main__":
    main()
