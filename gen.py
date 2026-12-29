"""Synthetic puzzle generators: new puzzle types, harder variants of known families, and held-out types.

python gen.py --kit <starter kit dir> --out data/ [--n-train 4500] [--seed 7]

Writes:
  train_mixed.jsonl  kit puzzles + NOVEL types + HARDER variants (the submitted model's training data)
  train_kit.jsonl    the same number of puzzles from the kit only (ablation)
  eval.jsonl         labelled local benchmark: seen (kit dev) / harder / unseen (HELDOUT types, never trained on)
Every answer is computed by code; where a puzzle could be ambiguous, uniqueness is checked by brute force.
"""
import argparse
import itertools
import json
import math
import os
import random
from collections import Counter, defaultdict

NAMES = ("Aarav Aditi Arjun Bhavna Charu Deepak Diya Esha Farhan Gauri Harsh Ishaan Jaya Kabir Kavya Leela Manish "
         "Meera Nikhil Omkar Pooja Priya Rahul Ravi Rohan Sneha Suresh Tanvi Tarun Uma Varun Yash Zoya Irfan").split()
HINT = {"name": "Answer with just the name.", "integer": "Answer with just the integer.",
        "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces.",
        "direction": "Answer with just the direction (e.g. North, South-West).",
        "day": "Answer with just the day of the week."}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def people(R, n):
    return R.sample(NAMES, n)


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# ------------------------------------------------------------------ novel types (used for training)
def knights(R, lvl):
    n = 3
    P = people(R, n)
    T, F = R.choice([("knight", "knave"), ("truth-teller", "liar"), ("honest villager", "dishonest villager")])

    def stmt(i):
        j, k = R.sample([x for x in range(n) if x != i], 2)
        c = R.randrange(5)
        if c == 0:
            return f"{P[j]} is a {F}", lambda a: not a[j]
        if c == 1:
            return f"{P[j]} is a {T}", lambda a: a[j]
        if c == 2:
            return f"{P[j]} and {P[k]} are of the same type", lambda a: a[j] == a[k]
        if c == 3:
            return f"exactly one of us three is a {T}", lambda a: sum(a) == 1
        return f"at least one of {P[j]} and {P[k]} is a {F}", lambda a: not (a[j] and a[k])
    S = [stmt(i) for i in range(n)]
    ok, lines = [], []
    for a in itertools.product([True, False], repeat=n):
        bad = next((i for i in range(n) if S[i][1](a) != a[i]), None)
        d = ", ".join(f"{P[i]} {T if a[i] else F}" for i in range(n))
        if bad is None:
            ok.append(a)
            lines.append(f"- {d}: every statement fits. Consistent.")
        else:
            lines.append(f"- {d}: {P[bad]}'s statement would be {'false' if a[bad] else 'true'}, "
                         f"but {P[bad]} is a {T if a[bad] else F}. Impossible.")
    if len(ok) != 1:
        return None
    a = ok[0]
    q = f"On an island, every person is either a {T}, who always tells the truth, or a {F}, who always lies. You meet {join(P)}.\n"
    q += "\n".join(f'{P[i]} says: "{S[i][0][0].upper() + S[i][0][1:]}."' for i in range(n))
    sol = f"A {T}'s statement must be true and a {F}'s statement must be false. Test every case.\n" + "\n".join(lines) + "\n"
    if sum(a) in (1, 2) and R.random() < .5:
        want = sum(a) == 1
        who = P[[i for i in range(n) if a[i] == want][0]]
        return q + f"\nExactly one of them is a {T if want else F}. Who is it?", who, "name", sol + f"So the only {T if want else F} is {who}."
    return q + f"\nHow many of the three are {T}s?", sum(a), "integer", sol + f"The number of {T}s is {sum(a)}."


def ordering(R, lvl):
    n = R.randint(4, 6)
    P = people(R, n)
    more, less, top, bot = R.choice([("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
                                     ("heavier", "lighter", "heaviest", "lightest"), ("faster", "slower", "fastest", "slowest")])
    cl = [(i, i + 1) for i in range(n - 1)]
    extra = R.choice([(i, j) for i in range(n) for j in range(i + 2, n)])
    cl.append(extra)
    R.shuffle(cl)
    txt = [f"{P[i]} is {more} than {P[j]}" if R.random() < .5 else f"{P[j]} is {less} than {P[i]}" for i, j in cl]
    k = R.randint(1, n)
    ask, ans = R.choice([(f"Who is the {nth(k)} {top}" if k > 1 else f"Who is the {top}", P[k - 1]),
                         (f"Who is the {nth(k)} {bot}" if k > 1 else f"Who is the {bot}", P[n - k])])
    q = f"{join(R.sample(P, n))} are compared. " + ". ".join(txt) + f". {ask}?"
    sol = "Write each fact with > meaning '" + more + " than'.\n" + "\n".join(f"{P[i]} > {P[j]}" for i, j in cl)
    sol += f"\nChain them: {' > '.join(P)}.\nCounting along the chain, the answer is {ans}."
    return q, ans, "name", sol


def row_rank(R, lvl):
    A, B = people(R, 2)
    l, r = R.randint(4, 30), R.randint(4, 30)
    c = R.randrange(3)
    if c == 0:
        n = l + r - 1
        return (f"In a class, {A} is ranked {nth(l)} from the top and {nth(r)} from the bottom. How many students are in the class?",
                n, "integer", f"{A} is counted from both ends, so total = {l} + {r} - 1 = {n}.")
    if c == 1:
        n = l + r + R.randint(1, 15)
        b = n - l - r
        return (f"In a queue of {n} people, {A} is {nth(l)} from the front and {B} is {nth(r)} from the back, and {A} is ahead of {B}. "
                f"How many people stand between them?", b, "integer",
                f"{B} is at position {n} - {r} + 1 = {n - r + 1} from the front.\nBetween positions {l} and {n - r + 1}: {n - r + 1} - {l} - 1 = {b}.")
    d = R.randint(2, 9)
    n = l + d + r - 1
    return (f"In a row, {A} is {nth(l)} from the left end and {B} is {nth(r)} from the right end. They swap places, and {A} becomes "
            f"{nth(l + d)} from the left end. How many people are in the row?", n, "integer",
            f"After the swap {A} stands where {B} stood. That seat is {nth(r)} from the right and {nth(l + d)} from the left.\n"
            f"Total = {l + d} + {r} - 1 = {n}.")


def venn(R, lvl):
    x, y = R.sample("tea coffee cricket football chess music dancing painting Hindi French".split(), 2)
    a, b, both, none = R.randint(5, 40), R.randint(5, 40), R.randint(3, 20), R.randint(0, 15)
    A, B, N = a + both, b + both, a + b + both + none
    base = f"In a group of {N} people, {A} like {x} and {B} like {y}. "
    c = R.randrange(3)
    if c == 0:
        return (base + f"{both} like both. How many like neither?", none, "integer",
                f"Like at least one = {A} + {B} - {both} = {A + B - both}.\nNeither = {N} - {A + B - both} = {none}.")
    if c == 1:
        return (base + f"{none} like neither. How many like both?", both, "integer",
                f"Like at least one = {N} - {none} = {N - none}.\nBoth = {A} + {B} - {N - none} = {both}.")
    return (base + f"{none} like neither. How many like only {x}?", a, "integer",
            f"Like at least one = {N} - {none} = {N - none}.\nBoth = {A} + {B} - {N - none} = {both}.\nOnly {x} = {A} - {both} = {a}.")


def ages(R, lvl):
    A, B = people(R, 2)
    k, y, b = R.randint(2, 5), R.randint(2, 12), R.randint(3, 15)
    a = k * b
    if R.random() < .5:
        s = a + b + 2 * y
        return (f"{A} is {k} times as old as {B}. In {y} years the sum of their ages will be {s}. How old is {A} now?", a, "integer",
                f"Let {B} be x, so {A} is {k}x.\nIn {y} years: x + {k}x + {2 * y} = {s}, so {k + 1}x = {s - 2 * y} and x = {b}.\n{A} = {k} x {b} = {a}.")
    d = a - b
    return (f"{A} is {d} years older than {B}. {y} years ago, {A} was {k} times as old as {B}. How old is {B} now?", b + y, "integer",
            f"Let {B}'s age {y} years ago be x. Then {A} was x + {d} = {k}x, so {k - 1}x = {d} and x = {b}.\n{B} now = {b} + {y} = {b + y}.")


def syllogism(R, lvl):
    X, Y, Z = R.sample("roses flowers poets singers dancers rivers lamps chairs doctors runners pilots engineers zibs wugs blickets".split(), 3)
    forms = {("all", "all"): {("all", 0), ("some", 0)}, ("all", "no"): {("no", 0), ("no", 1), ("somenot", 0)},
             ("some", "all"): {("some", 0), ("some", 1)}, ("some", "no"): {("somenot", 0)},
             ("all", "some"): set(), ("some", "some"): set(), ("no", "all"): set()}
    f = R.choice(list(forms))
    say = {"all": "All {} are {}", "some": "Some {} are {}", "no": "No {} are {}", "somenot": "Some {} are not {}"}
    c = R.choice([("all", 0), ("some", 0), ("no", 0), ("somenot", 0), ("some", 1)])
    concl = say[c[0]].format(*((X, Z) if c[1] == 0 else (Z, X)))
    # model check: which of the 8 regions (x,y,z) are inhabited; every class is non-empty
    regs = list(itertools.product([0, 1], repeat=3))

    def holds(form, i, j, w):
        if form == "all":
            return all(r[j] for r in w if r[i])
        if form == "some":
            return any(r[i] and r[j] for r in w)
        if form == "no":
            return not any(r[i] and r[j] for r in w)
        return any(r[i] and not r[j] for r in w)
    counter, valid = None, True
    for m in range(1, 256):
        w = [regs[t] for t in range(8) if m >> t & 1]
        if not all(any(r[i] for r in w) for i in range(3)):
            continue
        if holds(f[0], 0, 1, w) and holds(f[1], 1, 2, w):
            i, j = (0, 2) if c[1] == 0 else (2, 0)
            if not holds(c[0], i, j, w):
                valid = False
                if counter is None or len(w) < len(counter):
                    counter = w
    p1, p2 = say[f[0]].format(X, Y), say[f[1]].format(Y, Z)
    q = (f"Assume the statements are true and that at least one member of each group exists.\nStatement 1: {p1}.\nStatement 2: {p2}.\n"
         f"Conclusion: {concl}.\nDoes the conclusion definitely follow? Answer yes or no.")
    if valid:
        sol = (f"Try to build a case where both statements hold but the conclusion fails.\nCombining '{p1}' with '{p2}' through the shared "
               f"group {Y}, no such case exists, so the conclusion '{concl}' is forced.")
    else:
        desc = []
        for r in counter:
            inn = [g for g, v in zip((X, Y, Z), r) if v]
            desc.append("one thing in " + (" and ".join(inn) + " only" if inn else "none of the groups"))
        sol = (f"Look for a counterexample. Suppose there is {'; '.join(desc)}.\nBoth statements hold here, but '{concl}' is false, "
               f"so it does not definitely follow.")
    return q, "yes" if valid else "no", "word", sol


def odd_one(R, lvl):
    def prime(n):
        return n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))
    m = R.choice([3, 4, 6, 7, 8, 9, 11, 13])
    props = [("a prime number", prime), ("a perfect square", lambda n: math.isqrt(n) ** 2 == n),
             ("a multiple of %d" % m, lambda n: n % m == 0),
             ("a perfect cube", lambda n: round(n ** (1 / 3)) ** 3 == n)]
    name, f = R.choice(props)
    good = [n for n in range(5, 400) if f(n)]
    if len(good) < 4:
        return None
    xs = R.sample(good, 4)
    odd = R.choice([n for n in range(5, 400) if not f(n)])
    xs.append(odd)
    R.shuffle(xs)
    return (f"Four of these five numbers are each {name}; one is not. Which is the odd one out: {', '.join(map(str, xs))}?", odd, "integer",
            f"Check each number for being {name}:\n" + "\n".join(f"{x}: {'yes' if f(x) else 'no'}" for x in xs) + f"\nThe odd one out is {odd}.")


def painted_cube(R, lvl):
    n = R.randint(3, 9)
    f, v, e = R.choice([(3, 8, "the 8 corners"), (2, 12 * (n - 2), f"12 edges x ({n} - 2) = {12 * (n - 2)}"),
                        (1, 6 * (n - 2) ** 2, f"6 faces x ({n} - 2)^2 = {6 * (n - 2) ** 2}"),
                        (0, (n - 2) ** 3, f"inner cube ({n} - 2)^3 = {(n - 2) ** 3}")])
    q = (f"A solid cube is painted red on all six faces and then cut into {n ** 3} equal small cubes. How many small cubes have "
         + ("no painted face?" if f == 0 else f"exactly {f} painted face{'s' if f > 1 else ''}?"))
    return q, v, "integer", f"{n ** 3} = {n}^3, so there are {n} small cubes along each edge.\nCubes with {f} painted faces: {e}."


def op_swap(R, lvl):
    ops = ["+", "-", "x", "/"]
    while True:
        p = ops[:]
        R.shuffle(p)
        if all(a != b for a, b in zip(ops, p)):
            break
    m = dict(zip(ops, p))
    inv = {v: k for k, v in m.items()}
    a, d = R.randint(2, 40), R.randint(2, 9)
    b = d * R.randint(2, 9)
    e, f = R.randint(2, 9), R.randint(2, 9)
    real = R.choice([[a, "+", b, "/", d, "-", e], [b, "/", d, "x", e, "+", a], [a, "-", e, "x", f, "+", b], [a, "x", e, "-", b, "/", d]])
    shown = " ".join(inv[t] if t in inv else str(t) for t in real)
    rs = " ".join(map(str, real))
    val = eval(rs.replace("x", "*"))
    steps, toks = [], list(real)
    for grp in (("x", "/"), ("+", "-")):
        i = 0
        while i < len(toks):
            if toks[i] in grp:
                r = int(eval(f"{toks[i - 1]}{toks[i].replace('x', '*')}{toks[i + 1]}"))
                steps.append(f"{toks[i - 1]} {toks[i]} {toks[i + 1]} = {r}")
                toks[i - 1:i + 2] = [r]
            else:
                i += 1
    q = "In a certain code, " + ", ".join(f"'{o}' means '{m[o]}'" for o in ops) + f". Using the usual order of operations, what is the value of {shown}?"
    return q, int(val), "integer", f"Replace each symbol by its meaning: {rs}.\nMultiplication and division first, then left to right:\n" + "\n".join(steps)


def symbols(R, lvl):
    A, B, C = R.sample("apple banana mango star circle square triangle book pen".split(), 3)
    a, b, c = (R.randint(1, 15) for _ in range(3))
    k = R.randint(2, 4)
    return (f"Each item has a fixed value. {k} x {A} = {k * a}. {A} + {B} = {a + b}. {B} + {C} + {C} = {b + 2 * c}. What is {A} + {B} x {C}? "
            f"Use the usual order of operations.", a + b * c, "integer",
            f"{A} = {k * a} / {k} = {a}.\n{B} = {a + b} - {a} = {b}.\n2 x {C} = {b + 2 * c} - {b} = {2 * c}, so {C} = {c}.\n"
            f"{A} + {B} x {C} = {a} + {b} x {c} = {a} + {b * c} = {a + b * c}.")


def one_true(R, lvl):
    cols = R.sample("red blue green yellow white".split(), 3)
    item = R.choice(["prize", "key", "ring", "gold coin"])

    def st(i):
        j = R.randrange(3)
        t = f"The {item} is {{}}in the {cols[j]} box"
        return (t.format(""), lambda p: p == j) if R.random() < .5 else (t.format("not "), lambda p: p != j)
    S = [st(i) for i in range(3)]
    want = R.choice([1, 2])
    good, lines = [], []
    for p in range(3):
        v = [s[1](p) for s in S]
        lines.append(f"If it is in the {cols[p]} box: labels are " + ", ".join(f"{cols[i]} {'true' if v[i] else 'false'}" for i in range(3))
                     + f" -> {sum(v)} true" + (" (fits)." if sum(v) == want else "."))
        if sum(v) == want:
            good.append(p)
    if len(good) != 1:
        return None
    q = (f"A {item} is hidden in one of three boxes: {join(cols)}. Each box has a label.\n" + "\n".join(f"{cols[i].capitalize()} box: \"{S[i][0]}.\"" for i in range(3))
         + f"\nExactly {'one label is' if want == 1 else 'two labels are'} true. Which box holds the {item}?")
    return q, cols[good[0]], "word", "Try each box.\n" + "\n".join(lines)


def pigeon(R, lvl):
    c = R.sample("red blue green black white brown".split(), 3)
    n = [R.randint(3, 15) for _ in c]
    base = f"A drawer holds {n[0]} {c[0]}, {n[1]} {c[1]} and {n[2]} {c[2]} socks. Socks are taken out in the dark, one at a time. "
    if R.random() < .5:
        k = R.randint(2, 3)
        v = 3 * (k - 1) + 1
        return (base + f"What is the least number that must be taken to be certain of having {k} socks of the same colour?", v, "integer",
                f"Worst case: {k - 1} of each of the 3 colours, which is {3 * (k - 1)} socks, with no {k} alike.\nOne more forces it: {3 * (k - 1)} + 1 = {v}.")
    v = n[1] + n[2] + 1
    return (base + f"What is the least number that must be taken to be certain of having at least one {c[0]} sock?", v, "integer",
            f"Worst case: all {n[1]} {c[1]} and {n[2]} {c[2]} socks come first, {n[1] + n[2]} socks.\nThe next must be {c[0]}: {n[1] + n[2]} + 1 = {v}.")


WORDS = ("planet plane plant plastic plate market marble margin marine marker stone storm story stove store candle candy canal cannon canvas "
         "bright bridge brick bring brisk").split()


def dictionary(R, lvl):
    g = R.randrange(5) * 5
    ws = WORDS[g:g + 5]
    s = sorted(ws)
    k = R.randint(1, 5)
    R.shuffle(ws)
    return (f"If these words are arranged in dictionary order, which word comes {nth(k)}? {', '.join(ws)}", s[k - 1], "word",
            "Compare letter by letter; when one word is the start of another, the shorter comes first.\nOrder: " + ", ".join(f"{i + 1}. {w}" for i, w in enumerate(s))
            + f".\nThe {nth(k)} word is {s[k - 1]}.")


def counting(R, lvl):
    n = R.randint(5, 20)
    c = R.randrange(4)
    if c == 0:
        return (f"At a party, {n} people each shake hands exactly once with every other person. How many handshakes take place?", n * (n - 1) // 2, "integer",
                f"Each of {n} people shakes {n - 1} hands, and each handshake is counted twice: {n} x {n - 1} / 2 = {n * (n - 1) // 2}.")
    if c == 1:
        return (f"{n} players enter a knockout tournament where every match eliminates exactly one player. How many matches are needed to find the winner?", n - 1,
                "integer", f"All but one player must be eliminated, one per match: {n} - 1 = {n - 1}.")
    if c == 2:
        return (f"In a league, {n} teams each play every other team twice. How many matches are played?", n * (n - 1), "integer",
                f"Pairs of teams = {n} x {n - 1} / 2 = {n * (n - 1) // 2}. Two matches per pair: {n * (n - 1)}.")
    a, b = R.randint(2, 4), R.randint(2, 4)
    v = math.comb(a + b, a)
    grid = [[math.comb(i + j, i) for j in range(b + 1)] for i in range(a + 1)]
    return (f"On a grid of streets, a person walks from one corner to the opposite corner, {b} blocks east and {a} blocks north, moving only east or north. "
            f"How many different routes are there?", v, "integer", "Routes to each crossing = routes from the west + routes from the south. Row by row:\n"
            + "\n".join(" ".join(map(str, r)) for r in grid) + f"\nThe final crossing has {v} routes.")


def shuffle_items(R, lvl):
    n = R.randint(3, 5)
    P = people(R, n)
    I = R.sample("ball book pen cup hat kite drum lamp".split(), n)
    st = dict(zip(P, I))
    q = "At the start, " + join(f"{p} has the {i}" for p, i in st.items()) + ". "
    sol = "Track who holds what.\nStart: " + ", ".join(f"{p}={i}" for p, i in st.items())
    for t in range(R.randint(3, 6)):
        a, b = R.sample(P, 2)
        st[a], st[b] = st[b], st[a]
        q += f"{R.choice(['Then', 'Next,', 'After that,'])} {a} and {b} swap items. "
        sol += f"\n{a} <-> {b}: " + ", ".join(f"{p}={i}" for p, i in st.items())
    p = R.choice(P)
    if R.random() < .5:
        return q + f"Which item does {p} have at the end?", st[p], "word", sol + f"\n{p} ends with the {st[p]}."
    return q + f"Who has the {st[p]} at the end?", p, "name", sol + f"\nThe {st[p]} is with {p}."


def machine(R, lvl):
    x = R.randint(2, 20)
    q, sol, v = f"A machine starts with the number {x} and applies these steps in order.\n", f"Start: {x}.", x
    for i in range(1, R.randint(4, 7)):
        c, k = R.randrange(5), R.randint(2, 9)
        if c == 0:
            t, w = f"Add {k}.", v + k
        elif c == 1 and v < 300:
            t, w = f"Multiply by {k}.", v * k
        elif c == 2:
            t, w = f"Subtract {k}.", v - k
        elif c == 3:
            t, w = "If the number is even, halve it; otherwise add 1.", v // 2 if v % 2 == 0 else v + 1
        else:
            t, w = f"If the number is greater than {k * 5}, subtract {k * 3}; otherwise add {k}.", v - k * 3 if v > k * 5 else v + k
        q += f"Step {i}: {t}\n"
        sol += f"\nStep {i}: {t} {v} -> {w}."
        v = w
    return q + "What is the final number?", v, "integer", sol


def if_then(R, lvl):
    P = people(R, R.randint(4, 6))
    n = len(P)
    val, rules, der = {P[0]: R.random() < .5}, [], []
    s = {True: "attends", False: "does not attend"}
    for i in range(1, n):
        a, v = P[i - 1], R.random() < .5
        val[P[i]] = v
        if R.random() < .5:
            rules.append(f"If {a} {s[val[a]]}, then {P[i]} {s[v]}.")
            der.append(f"{a} {s[val[a]]}, so {P[i]} {s[v]}.")
        else:
            rules.append(f"If {P[i]} {s[not v]}, then {a} {s[not val[a]]}.")
            der.append(f"If {P[i]} {s[not v]} then {a} {s[not val[a]]}, which is false; so {P[i]} {s[v]}.")
    R.shuffle(rules)
    q = f"{join(R.sample(P, n))} are invited to a meeting.\n" + "\n".join(rules) + f"\nIt is known that {P[0]} {s[val[P[0]]]}.\n"
    sol = f"Start from the known fact: {P[0]} {s[val[P[0]]]}.\n" + "\n".join(der) + "\n"
    if R.random() < .5:
        k = sum(val.values())
        return q + "How many of them attend?", k, "integer", sol + f"Attending: {join([p for p in P if val[p]]) if k else 'nobody'}. Total {k}."
    return q + f"Does {P[-1]} attend? Answer yes or no.", "yes" if val[P[-1]] else "no", "word", sol


def matrix(R, lvl):
    c = R.randrange(3)
    f, d = [(lambda a, b: a + b, "first + second"), (lambda a, b: a * b, "first x second"), (lambda a, b: a * a + b, "first squared + second")][c]
    rows = [(R.randint(2, 12), R.randint(2, 12)) for _ in range(3)]
    if len(set(rows)) < 3 or any(a == b == 2 for a, b in rows):
        return None
    t = [(a, b, f(a, b)) for a, b in rows]
    q = "In each row, the third number is obtained from the first two by the same rule. Find the missing number.\n" + "\n".join(
        f"Row {i + 1}: {a}, {b}, {x if i < 2 else '?'}" for i, (a, b, x) in enumerate(t))
    a, b, x = t[2]
    show = {0: "{} + {} = {}", 1: "{} x {} = {}", 2: "{}^2 + {} = {}"}[c]
    return q, x, "integer", f"Try third = {d}.\n" + "\n".join(f"Row {i + 1}: " + show.format(*t[i]) + ", matches." for i in range(2)) + "\nRow 3: " + show.format(a, b, x) + "."


def ineq(R, lvl):
    n = R.randint(4, 6)
    L = R.sample("ABCDEFGHJKLMPQRST", n)
    rel = [R.choice([">", ">=", "="]) for _ in range(n - 1)]
    i, j = sorted(R.sample(range(n), 2))
    seg = rel[i:j]
    c = R.choice([">", ">=", "="])
    strict, alleq = ">" in seg, all(r == "=" for r in seg)
    ok = {">": strict, ">=": True, "=": alleq}[c]
    st = " ".join(x for p in zip(L, rel + [""]) for x in p).strip()
    return (f"Given: {st} (>= means 'greater than or equal to'). Is the conclusion {L[i]} {c} {L[j]} definitely true? Answer yes or no.", "yes" if ok else "no", "word",
            f"Path from {L[i]} to {L[j]} uses: {', '.join(seg)}.\n" + ("It contains a strict >, so " + f"{L[i]} > {L[j]}." if strict else
            f"All links are =, so {L[i]} = {L[j]}." if alleq else f"No strict > and not all =, so only {L[i]} >= {L[j]} is certain.")
            + f"\nThe conclusion {L[i]} {c} {L[j]} is {'definitely true' if ok else 'not definitely true'}.")


def assign(R, lvl):
    n = R.choice([3, 4])
    P = people(R, n)
    kind, vals = R.choice([("pet", "cat dog parrot rabbit"), ("drink", "tea coffee juice milk"), ("sport", "cricket hockey tennis chess"), ("colour", "red blue green yellow")])
    V = R.sample(vals.split(), n)
    sol_map = dict(zip(P, V))
    poss = {p: set(V) for p in P}
    clues, lines = [], []
    left = list(P)
    while len(left) > 1:
        p = left.pop(0)
        for v in sorted(poss[p] - {sol_map[p]}):
            clues.append(f"{p} does not have the {v}." if kind == "pet" else f"{p} did not choose {v}.")
        lines.append(f"{p}: the options {', '.join(sorted(poss[p] - {sol_map[p]}))} are ruled out by the clues, so {p} -> {sol_map[p]}.")
        for o in left:
            poss[o].discard(sol_map[p])
    lines.append(f"{left[0]} takes what is left: {sol_map[left[0]]}.")
    R.shuffle(clues)
    p = R.choice(P)
    q = f"{join(R.sample(P, n))} each have a different {kind} from: {', '.join(sorted(V))}.\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(clues)) + "\n"
    if R.random() < .5:
        return q + f"Which {kind} goes with {p}?", sol_map[p], "word", "Eliminate options.\n" + "\n".join(lines)
    return q + f"Whose {kind} is {sol_map[p]}?", p, "name", "Eliminate options.\n" + "\n".join(lines) + f"\n{sol_map[p]} belongs to {p}."


def coins(R, lvl):
    a, b = R.sample([2, 5, 10, 20], 2)
    x, y = R.randint(2, 15), R.randint(2, 15)
    n, t = x + y, a * x + b * y
    lo, hi = min(a, b), max(a, b)
    h = (t - lo * n) // (hi - lo)
    ask = R.choice([lo, hi])
    v = h if ask == hi else n - h
    return (f"A box has {n} coins, all ₹{a} or ₹{b} coins, worth ₹{t} in total. How many ₹{ask} coins are there?", v, "integer",
            f"If all {n} coins were ₹{lo}, the total would be {lo * n}.\nThe extra {t} - {lo * n} = {t - lo * n} comes from ₹{hi} coins, each adding {hi - lo}: "
            f"{t - lo * n} / {hi - lo} = {h}.\nSo there are {h} ₹{hi} coins and {n - h} ₹{lo} coins.")


def points(R, lvl):
    A, B, C = people(R, 3)
    w, d = R.choice([(3, 1), (2, 1)])
    res = [R.choice("ADB") for _ in range(3)]
    T, sol, txt = {A: 0, B: 0, C: 0}, "", []
    for (x, y), r in zip([(A, B), (B, C), (A, C)], res):
        if r == "D":
            T[x] += d
            T[y] += d
            txt.append(f"{x} and {y} drew")
        else:
            win, lose = (x, y) if r == "A" else (y, x)
            T[win] += w
            txt.append(f"{win} beat {lose}")
        sol += f"{txt[-1]}: " + ", ".join(f"{k}={v}" for k, v in T.items()) + "\n"
    p = R.choice([A, B, C])
    return (f"In a mini-league a win gives {w} points, a draw {d} and a loss 0. Results: {'; '.join(txt)}. How many points does {p} finish with?", T[p], "integer",
            "Running totals:\n" + sol + f"{p} has {T[p]}.")


NOVEL = [knights, ordering, row_rank, venn, ages, syllogism, odd_one, painted_cube, op_swap, symbols, one_true, pigeon, dictionary, counting,
         shuffle_items, machine, if_then, matrix, ineq, assign, coins, points]


# ------------------------------------------------------------------ harder variants of known families
def chain(R, n):
    """Clue order where each clue fixes one new entity relative to a placed one, so the arrangement is unique."""
    pos = list(range(1, n + 1))
    R.shuffle(pos)
    out = [(0, None, pos[0])]
    for i in range(1, n - 1):
        j = min(R.sample(range(i), min(2, i)), key=lambda t: abs(pos[t] - pos[i]))
        out.append((i, j, pos[i]))
    return pos, out


def h_seating(R, lvl):
    n = lvl + 3 + R.randint(0, 1)
    P = people(R, n)
    pos, ch = chain(R, n)
    face = R.choice(["north", "south"])
    clues, sol = [], []
    for i, j, s in ch:
        if j is None:
            clues.append((i, f"{P[i]} sits {nth(s)} from the left end."))
            sol.append((i, f"{P[i]} is in seat {s}."))
        else:
            d = pos[i] - pos[j]
            side = "right" if d > 0 else "left"
            w = f"{nth(abs(d))} to the {side}" if abs(d) > 1 else f"immediately to the {side}"
            clues.append((i, f"{P[i]} sits {w} of {P[j]}."))
            sol.append((i, f"{P[j]} is in seat {pos[j]}, so {P[i]} is in seat {pos[j]} {'+' if d > 0 else '-'} {abs(d)} = {s}."))
    R.shuffle(clues)
    num = {i: k + 1 for k, (i, _) in enumerate(clues)}
    order = sorted(range(n), key=lambda i: pos[i])
    k = R.randint(1, n)
    a = P[order[n - k]]
    q = (f"{join(R.sample(P, n))} sit in a row of {n} seats, all facing {face}. Left and right are from the point of view of the people seated.\n"
         + "\n".join(f"{t + 1}. {c}" for t, (_, c) in enumerate(clues)) + f"\nWho sits {nth(k)} from the right end?")
    s = f"Number the seats 1 to {n} from the left end.\n" + "\n".join(f"Clue {num[i]}: {t}" for i, t in sol)
    s += f"\nOnly seat {pos[n - 1]} is free, so {P[n - 1]} sits there.\nOrder: {', '.join(P[i] for i in order)}.\n{nth(k)} from the right is seat {n} - {k} + 1 = {n - k + 1}: {a}."
    return q, a, "name", s


def h_scheduling(R, lvl):
    P = people(R, 7)
    pos, ch = chain(R, 7)
    ev = R.choice(["exam", "interview", "talk", "class"])
    clues, sol = [], []
    for i, j, s in ch:
        if j is None:
            clues.append((i, f"{P[i]}'s {ev} is on {DAYS[s - 1]}."))
            sol.append((i, clues[-1][1]))
        else:
            d = pos[i] - pos[j]
            clues.append((i, f"{P[i]}'s {ev} is exactly {abs(d)} day{'s' if abs(d) > 1 else ''} {'after' if d > 0 else 'before'} {P[j]}'s."))
            sol.append((i, f"{P[j]} is on {DAYS[pos[j] - 1]}, so {P[i]} is on {DAYS[s - 1]}."))
    R.shuffle(clues)
    num = {i: k + 1 for k, (i, _) in enumerate(clues)}
    q = (f"{join(R.sample(P, 7))} each have one {ev} in the same week, Monday to Sunday, all on different days.\n"
         + "\n".join(f"{t + 1}. {c}" for t, (_, c) in enumerate(clues)))
    s = "\n".join(f"Clue {num[i]}: {t}" for i, t in sol) + f"\nThe only day left is {DAYS[pos[6] - 1]}, for {P[6]}."
    i = R.randrange(7)
    if R.random() < .5:
        return q + f"\nOn which day is {P[i]}'s {ev}?", DAYS[pos[i] - 1], "day", s
    return q + f"\nWhose {ev} is on {DAYS[pos[i] - 1]}?", P[i], "name", s + f"\n{DAYS[pos[i] - 1]} is {P[i]}."


def h_direction(R, lvl):
    A = people(R, 1)[0]
    D = ["North", "East", "South", "West"]
    V = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    f, x, y = R.randrange(4), 0, 0
    k = R.randint(1, 15)
    x, y = V[f][0] * k, V[f][1] * k
    q = f"{A} starts at a point and walks {k} km towards the {D[f]}. "
    s = f"Start at (0, 0), North = +y, East = +x.\nWalk {k} km {D[f]}: ({x}, {y})."
    for _ in range(lvl + 2):
        t, w = R.choice([(1, "right"), (-1, "left"), (2, "around")])
        f, k = (f + t) % 4, R.randint(1, 15)
        x, y = x + V[f][0] * k, y + V[f][1] * k
        q += f"Then {A} turns {w} and walks {k} km. "
        s += f"\nTurn {w}, facing {D[f]}; walk {k} km: ({x}, {y})."
    if x == y == 0:
        return None
    a = "-".join(([] if y == 0 else ["North" if y > 0 else "South"]) + ([] if x == 0 else ["East" if x > 0 else "West"]))
    return q + f"In which direction is {A} from the starting point?", a, "direction", s + f"\n({x}, {y}) is {a} of the start."


def h_series(R, lvl):
    if R.random() < .5:
        a, d, dd, e = R.randint(1, 20), R.randint(1, 9), R.randint(1, 6), R.randint(1, 4)
        T, D1, D2 = [a], [d], [dd]
        for _ in range(6):
            T.append(T[-1] + D1[-1])
            D1.append(D1[-1] + D2[-1])
            D2.append(D2[-1] + e)
        return (f"Find the next term: {', '.join(map(str, T[:6]))}, ?", T[6], "integer",
                f"First differences: {', '.join(map(str, D1[:5]))}.\nSecond differences: {', '.join(map(str, D2[:4]))}.\nThese rise by {e} each time, "
                f"so the next second difference is {D2[4]}.\nNext first difference: {D1[4]} + {D2[4]} = {D1[5]}.\nNext term: {T[5]} + {D1[5]} = {T[6]}.")
    a, k, c = R.randint(1, 8), R.randint(2, 4), R.randint(1, 9)
    T = [a]
    for _ in range(5):
        T.append(T[-1] * k + c)
    return (f"Find the next term: {', '.join(map(str, T[:5]))}, ?", T[5], "integer",
            f"Ratios are a little above {k}, so try 'multiply by {k}, then add {c}'.\n" + "\n".join(f"{T[i]} x {k} + {c} = {T[i + 1]}" for i in range(5)))


def h_coding(R, lvl):
    W = "PLANET MARKET CANDLE BRIDGE SILVER GARDEN WINTER THUNDER JOURNEY CAPTAIN".split()
    w, u = R.sample(W, 2)
    a, b = R.randint(1, 6), R.randint(-6, -1)

    def enc(s):
        return "".join(chr((ord(c) - 65 + (a if i % 2 == 0 else b)) % 26 + 65) for i, c in enumerate(s))
    show = lambda s: ", ".join(f"{c}->{e}" for c, e in zip(s, enc(s)))
    return (f"In a code, {w} is written as {enc(w)}. How is {u} written in the same code?", enc(u), "sequence",
            f"Compare letters: {show(w)}.\nLetters in odd positions move {a} forward and letters in even positions move {-b} back (wrapping round the alphabet).\n"
            f"Apply to {u}: {show(u)}.\nThis gives {enc(u)}.")


HARDER = [h_seating, h_scheduling, h_direction, h_series, h_coding]


# ------------------------------------------------------------------ held-out types: NEVER used in training
def x_floors(R, lvl):
    n = R.randint(5, 6)
    P = people(R, n)
    pos, ch = chain(R, n)
    cl = []
    for i, j, s in ch:
        cl.append(f"{P[i]} lives on floor {s}." if j is None else f"{P[i]} lives {abs(pos[i] - pos[j])} floor{'s' if abs(pos[i] - pos[j]) > 1 else ''} "
                  f"{'above' if pos[i] > pos[j] else 'below'} {P[j]}.")
    R.shuffle(cl)
    i = R.randrange(n)
    return (f"A building has {n} floors numbered 1 (lowest) to {n}, with one person on each: {join(R.sample(P, n))}. " + " ".join(cl) + f" Who lives on floor {pos[i]}?", P[i], "name", "")


def x_dice(R, lvl):
    c = "red blue green yellow white black".split()
    R.shuffle(c)
    a, o = c[0], c[1]
    n1, n2 = c[2:4], c[4:6]
    return (f"The six faces of a cube are painted {join(sorted(c))}, one colour each. The four faces {join(n1 + n2)} all touch the {a} face. Which colour is opposite the {a} face?", o, "word", "")


def x_team(R, lvl):
    P = people(R, 5)
    rules = [(f"{a} and {b} cannot both be chosen", lambda t, a=a, b=b: not (a in t and b in t)) if R.random() < .5 else
             (f"if {a} is chosen, {b} must also be chosen", lambda t, a=a, b=b: a not in t or b in t) for a, b in (R.sample(P, 2) for _ in range(3))]
    m = R.choice(P)
    v = [t for t in itertools.combinations(P, 3) if m in t and all(r[1](t) for r in rules)]
    if not v:
        return None
    return (f"A team of exactly 3 is to be chosen from {join(P)}. {m} must be chosen. Also: " + "; ".join(r[0] for r in rules) + ". How many different teams are possible?", len(v), "integer", "")


def x_lamps(R, lvl):
    n, k = R.randint(8, 20), R.randint(3, 4)
    on = [False] * (n + 1)
    for s in range(1, k + 1):
        for i in range(s, n + 1, s):
            on[i] = not on[i]
    return (f"{n} lamps in a row, numbered 1 to {n}, are all off. Person 1 toggles every lamp, person 2 toggles every 2nd lamp (2, 4, ...), and so on, up to person {k}, "
            f"who toggles every {nth(k)} lamp. How many lamps are on at the end?", sum(on), "integer", "")


def x_analogy(R, lvl):
    t, f = R.choice([("n^2 + 1", lambda n: n * n + 1), ("n^3", lambda n: n ** 3), ("n(n+1)", lambda n: n * (n + 1)), ("3n - 2", lambda n: 3 * n - 2), ("n^2 - n", lambda n: n * n - n)])
    a, b, c = R.sample(range(3, 13), 3)
    return f"Complete the analogy using the same rule: {a} : {f(a)} :: {b} : {f(b)} :: {c} : ?", f(c), "integer", ""


def x_calories(R, lvl):
    A, B, C = people(R, 3)
    v = {A: R.randint(5, 30)}
    d, k = R.randint(2, 10), R.randint(2, 3)
    v[B] = v[A] + d
    v[C] = v[B] * k
    return (f"{B} has {d} more marbles than {A}. {C} has {k} times as many marbles as {B}. Together they have {sum(v.values())} marbles. How many marbles does {A} have?", v[A], "integer", "")


HELDOUT = [x_floors, x_dice, x_team, x_lamps, x_analogy, x_calories]


# ------------------------------------------------------------------
def make(fn, n, lvl, seed, split=None):
    R, out, seen, tries = random.Random(f"{fn.__name__}-{seed}-{lvl}"), [], set(), 0
    while len(out) < n and tries < n * 200:
        tries += 1
        r = fn(R, lvl)
        if r is None or r[0] in seen:
            continue
        q, a, t, s = r
        seen.add(q)
        a = str(a)
        low = q.lower()
        hint = "Answer with just yes or no." if a in ("yes", "no") else HINT[t]
        q = q.replace(" Answer yes or no.", "") + " " + hint
        d = dict(id=f"{fn.__name__}-{seed}-{len(out)}", family=fn.__name__, difficulty=lvl, answer_type=t, question=q, answer=a,
                 solution=f"{s}\nANSWER: {a}" if s else "")
        if split:
            d["split"] = split
        out.append(d)
    return out


def balanced(rows, n, R):
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    out = []
    for f in sorted(by):
        R.shuffle(by[f])
        out += by[f][: n // len(by)]
    return out


def dump(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows), dict(Counter(r.get("split", "train") for r in rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = random.Random(a.seed)
    train = [json.loads(l) for l in open(f"{a.kit}/data/train.jsonl")]
    dev = [json.loads(l) for l in open(f"{a.kit}/data/dev.jsonl")]
    kit_n, hard_n = int(a.n_train * .4), int(a.n_train * .12)
    novel_n = a.n_train - kit_n - hard_n
    mixed = balanced(train, kit_n, R)
    for fn in NOVEL:
        mixed += make(fn, novel_n // len(NOVEL), 3, a.seed)
    for fn in HARDER:
        mixed += make(fn, hard_n // len(HARDER), 4, a.seed)
    R.shuffle(mixed)
    ev = [dict(r, split="seen") for r in balanced(dev, 160, R)]
    for fn in HARDER:
        ev += make(fn, 24, 5, a.seed + 1000, "harder")
    for fn in HELDOUT:
        ev += make(fn, 25, 3, a.seed + 1000, "unseen")
    held = {r["question"] for r in ev}
    mixed = [r for r in mixed if r["question"] not in held]  # no eval question may appear in training
    dump(f"{a.out}/train_mixed.jsonl", mixed)
    kit = balanced([r for r in train if r["question"] not in held], len(mixed), random.Random(a.seed + 1))
    dump(f"{a.out}/train_kit.jsonl", kit)
    dump(f"{a.out}/eval.jsonl", ev)
    dump(f"{a.out}/eval_inputs.jsonl", [{"id": r["id"], "question": r["question"]} for r in ev])


if __name__ == "__main__":
    main()
