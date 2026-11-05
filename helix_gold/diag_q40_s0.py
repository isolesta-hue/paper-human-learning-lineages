"""Q40 S0 (EXAM_PARTS_DESIGN.md 5, read only; 2026-11-03): which element kinds and marks does each part of the base brain read?
A static count over the code -- no life, no exam item. For every method of worldmodel.WorldBooks (and every function / method of
integrated.py and distev.py) it lists the kind attributes it reads DIRECTLY (self.k_from, k_to, k_verb, k_particle, k_name,
k_at, k_number; the id lists from_ids, to_ids, at_ids) and, for WorldBooks, TRANSITIVELY through the self.<method>() calls it
makes. Then it groups the methods by the part that owns them (a fixed table below, read from the comments in
WorldBooks.__init__) and prints, per part, the kinds it cannot do without on the exam, where the converter conv-v1 gives only
the kinds ["at", "word", "picture", "boundary"] (conv_v1.py: no from / to / verb / particle / name / number).
What it does NOT see: a kind read through a variable whose name is not one of the attributes above (written as a lower bound),
and the flags' run-time gates (a method may only run under its flag -- the owner table is by name and comment, checked by hand).
    PYTHONDONTWRITEBYTECODE=1 python3 diag_q40_s0.py > diag_q40_s0.out
"""
import ast
import os

KATTR = {"k_from": "from", "k_to": "to", "k_verb": "verb", "k_particle": "particle", "k_name": "name", "k_at": "at",
         "k_number": "number", "from_ids": "from", "to_ids": "to", "at_ids": "at"}
EXAM_KINDS = {"at"}                                  # conv-v1's kinds that the body's kind names share ("at" only)
# part -> WorldBooks methods it owns (read from the comments in __init__ and each method's docstring)
OWNER = {
    "world-model books (+wm, stage A)": ["_book_add", "book_move", "repeats", "refresh"],
    "particles / start place (+bind)": ["learn_particles", "story_state"],
    "following (+track)": ["track_state"],
    "counting (+count, +succ)": ["learn_numbers", "number_word"],
    "until (stops)": ["learn_until"],
    "containment / relations (+contain)": ["relation_particles", "carries", "learn_rel"],
    "object properties (+props)": ["prop_of", "learn_props"],
    "gravity (+grav)": ["land", "gap_at"],
    "scale (+scale)": ["room_scale"],
    "room frame (+wmframe)": ["room_frame", "_frame_books", "tale_frame"],
    "trust / gate (+gate, +useful)": ["trusted", "part_ok", "quiet_parts", "use_sig", "_use_perm", "use_say", "_use_view",
                                      "_use_term", "_use_allowed", "grade_use", "grade_parts", "_shadow"],
    "branches (+branch)": ["learn_branches", "room_sign"],
    "views (+views, +vturn)": ["view_coords", "learn_views", "view_answer"],
    "goal (+goal)": ["goal_answer"],
    "self (+self)": ["self_answer"],
    "time axis (+timeline, +tlpred, +tlwhen)": ["tl_learn", "tl_land", "tl_answer", "tl_when_t", "tl_when_table",
                                                "tl_when_answer", "timeline_items", "tl_record", "next_items", "tl_hushed"],
    "general reader (+tlgen)": ["tlg_qwords", "tlg_story", "tlg_graph", "tlg_values", "tlg_bind", "tlg_answer"],
    "answer mixing (term)": ["term", "_term"],
}


def kinds_in(node):
    """kind attributes read anywhere inside node (any object's attribute: self.k_to, B.k_to, wm.to_ids ...)"""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and n.attr in KATTR:
            out.add(KATTR[n.attr])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "index" and n.args \
                and isinstance(n.args[0], ast.Constant) and n.args[0].value in set(KATTR.values()):
            out.add(n.args[0].value)                 # kinds.index("from") and the like
    return out


def self_calls(node):
    return {n.func.attr for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"}


def worldbooks():
    tree = ast.parse(open("worldmodel.py", encoding="utf-8").read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorldBooks")
    meths = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    direct = {m: kinds_in(n) for m, n in meths.items()}
    calls = {m: self_calls(n) & set(meths) for m, n in meths.items()}
    trans = {}
    for m in meths:
        seen, stack = set(), [m]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack += list(calls[x])
        trans[m] = set().union(*(direct[x] for x in seen if x != "__init__"))   # __init__ sets the ids, it does not read
    return meths, direct, calls, trans


def module_funcs(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            k = kinds_in(n)
            if k:
                out.append((n.name, n.lineno, k))
    return out


def main():
    meths, direct, calls, trans = worldbooks()
    print("== worldmodel.WorldBooks: kinds read (direct / through self calls)")
    for m in sorted(meths, key=lambda x: meths[x].lineno):
        if direct[m] or trans[m]:
            print(f"   {m:18s} line {meths[m].lineno:4d}: direct {sorted(direct[m]) or '-'}; with calls {sorted(trans[m])}")
    owned = {m for ms in OWNER.values() for m in ms}
    missing = [m for m in meths if m not in owned and m not in ("__init__", "__deepcopy__") and (direct[m] or trans[m])]
    print(f"   methods reading kinds but not in the owner table: {missing or 'none'}")
    print("\n== per part: kinds read (with calls); the exam (conv-v1) gives only 'at' of these")
    for part, ms in OWNER.items():
        ks = set().union(*(trans.get(m, set()) for m in ms))
        need = sorted(ks - EXAM_KINDS)
        print(f"   {part:42s} reads {sorted(ks) or '-'}; missing on the exam: {need or 'none'}")
    for path in ("integrated.py", "distev.py", "run_long.py"):
        print(f"\n== {path}: functions reading kinds (direct)")
        for name, line, k in module_funcs(path):
            print(f"   {name:24s} line {line:4d}: {sorted(k)}")
    print("\n== the converter's kinds (conv_v1.py line 160): ['at', 'word', 'picture', 'boundary']")


if __name__ == "__main__":
    main()
    os._exit(0)
