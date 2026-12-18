"""Helpers shared by the rule table and its checks: Morita's description file, cyclic tag systems, test configurations."""
import os, re

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
FRESH = ['a1', '00', 's0', 's1', 'S']                             # the cell symbols of the initial state


def load(name):
    """quintuples (state, symbol) -> (written symbol, L / R / Z, next state) of Morita's machine urtm<name>.txt"""
    path = os.path.join(DATA, f'urtm{name}.txt')
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found: run  python scripts/fetch_morita_table.py  first (see README)')
    rules = {}
    for p, a, w, d, q in re.findall(r'^\s*\[([^,\]]+),([^,\]]+),([^,\]]+),([-+0]),([^,\]]+)\]\.', open(path).read(), flags=re.M):
        rules[p.strip('_'), a] = (w, {'-': 'L', '+': 'R', '0': 'Z'}[d], q.strip('_'))
    return rules


def ctsh_run(C, v, fuel=10 ** 4):
    """cyclic tag system with halting condition, C = [w_1..w_{k-1}] over 'Y','N' (Morita, Def. 7.5).
    Returns 'HALT' ((Y v, 0) reached), 'NULL' (empty string) or None (fuel exhausted)."""
    m, k = 0, len(C) + 1
    for _ in range(fuel):
        if not v: return 'NULL'
        if v[0] == 'Y':
            if m == 0: return 'HALT'
            v = v[1:] + C[m - 1]
        else: v = v[1:]
        m = (m + 1) % k
    return None


def urtm_tape(C, v):
    """initial tape of the machine for (C, v): b w_{k-1}^R * ... w_1^R * b b v, head on the first symbol of v."""
    t = ['b']
    for w in reversed(C): t += [c.lower() for c in w[::-1]] + ['s']
    return t + ['b', 'b'] + [c.lower() for c in v]


def branch_for(u, rng, work=0.35, acell=0.1):
    """a configuration of the initial state whose first 2^K samples contain int(u) ones, K = len(u), stop cell in the second half."""
    K = len(u); smp = ['s1'] * int(u, 2) + ['s0'] * (2 ** K - int(u, 2)); rng.shuffle(smp)
    smp.insert(2 ** (K - 1) + 2 ** (K - 2), 'S')
    cells = ['a1', '00']
    for x in smp:
        while (z := rng.random()) < work + acell: cells.append('a1' if z < acell else '00')
        cells.append(x)
    return cells + rng.choices(FRESH, [.3, .4, .15, .14, .01], k=600)
