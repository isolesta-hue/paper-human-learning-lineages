"""D85 (2026-10-24): the reactive partner -- a parent who asks about what the child has just seen, from the words alone,
and (in "@askback") gives the answer back.

Findings 175-177: the self-signals Dami measures on heard sentences do not reach the question forms it answers (94% of the
answered forms never occur in heard material). The D85 premise peek (peek_d85_ten6.out) splits that root in two: the particle
binder is worth nothing in the heard Korean story (its scene gives the start: 0 of 38 changed) and right in every one once
the scene is taken away (+38 of 38) -- an unmet question form; the container is a pair deadlock with the tracker (the gate's
"+usepair" handles that, not this file).

The rule (one rule for every heard moment, applied by the world, not by the body): a heard moment that shows its scene --
the start cell and then the end cell, last -- after words that TELL where it starts (a source phrase "X ESEO") is asked
again from the words alone: the scene cells are taken away and the end is asked. The partner asks only what the words
decide (the start is a named thing's cell, a fact of the room; the motion word then decides the end), as a parent asks
what the child can answer. "@askback": the exchange the child hears = the question + the end cell given back
("partner-heard"). "@asknone" (control): the question only, no answer ("partner-asked") -- the same number of extra
sentences, the same words.
What this assumes: the source particle ESEO marks a told start (Korean worlds; an English-like world would need its own
source word -- the generator's job, not the body's); the scene is the last two cells (start, end); one exchange per heard
moment, added to the moment's own room (session), never held aside by itself (it joins the room's heard list before the
life draws its held-out share, so the life's random draws differ from the plain world: paired by seed, not by stream); in
the worlds "@ten" and "@sp" the rule meets only the Korean stories ("story-heard", 2 per motion word and room) -- the
other moments do not tell their start in words, so the partner does not ask them.
"""


def add(w, answer=True):
    """add the partner's exchanges to every room's heard list; returns how many were added."""
    eseo = getattr(w, "particle_of", {}).get("ESEO")
    if eseo is None:
        return 0
    kinds = list(w.kinds)
    k_from, k_to = kinds.index("from"), kinds.index("to")
    n = 0
    for cat in w.categories[1:]:
        extra = []
        for _, sent, _ in cat.get("heard", []):
            sent = list(sent)
            if len(sent) < 4 or int(w.kind_of[sent[-2]]) != k_from or int(w.kind_of[sent[-1]]) != k_to:
                continue
            words = sent[:-2]
            if eseo not in words or any(int(w.kind_of[x]) in (k_from, k_to) for x in words):
                continue
            extra.append(("partner-heard", words + [sent[-1]], []) if answer else ("partner-asked", words, []))
        if extra:
            cat["heard"] = cat["heard"] + extra
            n += len(extra)
    w.partner_added = n
    return n
