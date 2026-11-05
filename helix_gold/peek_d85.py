"""D85 premise peek (a check, never a result; records only -- no outcome key, no test item is read): before the reactive-
partner world is designed, test its premise PART BY PART on the state of the finding-177 life (the @ten / @sp ALL+useful life of
seed 0, cut after session K as peek_d83.py does). Finding 177 read one root for all three silent parts (bind, contain, wmctx):
"the question form is never met in heard sentences". Two readings of the peek_d83 records disagree with that for contain:
  (A) PAIR -- in the contain stories' form the tracker's net was 0 (right on beside, wrong on inside) and contain changed
      nothing; contain moves a contained thing only through the tracker, so each alone may be worthless and the two together
      right: a deadlock of the one-part-at-a-time test, not a missing form. Checked on the heard contain stories: the score
      (right +1, silent 0, wrong -1, the gate's own rule) with the parts speaking now, + track, + contain, + both.
  (B) FORM -- the heard Korean story carries its scene (from-cell, to-cell), so the start is given and the particle binder is
      never needed; the test story has no scene. The partner's question = the same heard story with the scene taken away,
      the end cell asked. Checked: bind's marginal (with - without) in the heard form and in that question form.
Both read only heard material (sentences the life has already heard, and those sentences with their scene cells removed).
    python3 peek_d85.py K [world=ten]"""
import os, pickle, subprocess, sys, time

import torch

import lab2 as L_
import run_long as RL
import run_w7pilot as P

k = int(sys.argv[1])
world = sys.argv[2] if len(sys.argv) > 2 else "ten"
cond = P.cond(world, "ALL") + "+useful"
rp = RL.resume_path(cond, 0)
if os.path.exists(rp):
    os.remove(rp)
t0 = time.time()
r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP=str(k)), capture_output=True, text=True)
st = pickle.load(open(rp, "rb"))
os.remove(rp)
wm = st["vars"]["me"].model.wm
w = wm.learner.w
print(f"peek {cond} seed 0 after session {st['i'] + 1} (cut exit {r.returncode}, {time.time() - t0:.0f} s)")
heard = set(tuple(x) for x in wm.use_heard)
on = [(p, a) for p, a in __import__("worldmodel").GATED if getattr(wm, a, False)]


def items_of(kind):
    out = []
    for cat in w.categories[1:]:
        for kd, sent, _ in cat.get("heard", []):
            if kd == kind and tuple(sent) in heard:
                out.append(list(sent))
    return out


def score(cx, t, acting):
    ok = wm._use_allowed(cx)
    with torch.no_grad():
        o = wm._use_view(frozenset(acting))._term(cx)
    o = torch.where(ok, o, torch.zeros_like(o))
    best = o.max(1)
    pred = torch.where(best.values > 0, best.indices, torch.full_like(best.indices, -1))
    s = (pred == t).long() - ((pred >= 0) & (pred != t)).long()
    return int(s.sum()), int((s > 0).sum()), int((s < 0).sum()), len(s)


def table(name, items, sets):
    cx, t = L_.items_tensor(items)
    sig = wm.use_sig([x for x in cx[0].tolist() if x >= 0])
    now = frozenset(a for p, a in on if wm.use_say(p, sig))
    print(f"  {name}: {len(items)} sentences, form {'/'.join(w.kinds[x] for x in sig)}, speaking now: {sorted(now) or 'none'}")
    for label, extra, drop in sets:
        acting = (now | set(extra)) - set(drop)
        net, right, wrong, n = score(cx, t, acting)
        print(f"      {label:28s} acting {sorted(acting) or ['none']}: net {net:+4d}  right {right:3d}  wrong {wrong:3d}  of {n}")


# (A) the contain stories as heard: context = all but the end cell, answer = the end cell (the gate's own split)
by_rel = {}
for s in items_of("contain-heard"):
    rel = "inside (ANE)" if any(x == w.particle_of["ANE"] for x in s) else "beside (YEOPE)"
    by_rel.setdefault(rel, []).append((s[:-1], int(s[-1])))
print("(A) PAIR -- heard contain stories")
for rel, items in sorted(by_rel.items()):
    table(rel, items, [("now", [], []), ("+ track", ["track"], []), ("+ contain", ["contain"], []),
                       ("+ track + contain", ["track", "contain"], []), ("- track - contain", [], ["track", "contain"])])

# (B) the Korean stories: heard form [words.., VERB, from, | to] vs the partner's question [words.., VERB | to]
sto = items_of("story-heard")
print("(B) FORM -- heard Korean stories")
if sto:
    heard_form = [(s[:-1], int(s[-1])) for s in sto]
    question = [(s[:-2], int(s[-1])) for s in sto]
    for name, items in (("heard form (scene given)", heard_form), ("partner question (scene taken away)", question)):
        table(name, items, [("now", [], []), ("+ bind", ["bind"], []), ("- bind", [], ["bind"]),
                            ("+ bind + track", ["bind", "track"], []), ("- bind - track", [], ["bind", "track"])])
else:
    print("  none heard yet")
print("exit 0")
