"""Checks of the 56-dimensional variant for thermalization, build(turns=True).   python check_thermal.py"""
import math, random, warnings
from itertools import product
import numpy as np, numba as nb
import ruleset as ct, tagsys as cd, tagsys as sm
warnings.filterwarnings('ignore', message='.*encountered in matmul')

FRESH, IN, W = ct.FRESH, ct.IN, ct.W
T54 = ct.build(); T56 = ct.build(turns=True)
A54, A56 = ct.arrays(*T54[:2]), ct.arrays(*T56[:2]); LET = T56[3]
R, E, D, _ = T56; S, X, si, xi, Q, Y = A56; L = np.array([int(D[q] == 'R') for q in S]); L54 = np.array([int(T54[2][q] == 'R') for q in A54[0]])
enc = lambda c: np.array([xi[x] for x in c])


@nb.njit
def full(Q, Y, L, c, q, k, fuel, a2, r, tp):
    """runs to the end: state, position, steps, sum over the orbit of the number of a2 cells, first and last number, steps until r, turns"""
    n = len(c); m = 0
    for x in c: m += x == a2
    first = m; tot = m; tr = -1; turns = 0
    for t in range(fuel):
        if q == r and tr < 0: tr = t
        i = k if L[q] else (k - 1) % n; p = Q[q, c[i]]
        if p < 0: return q, k, t, tot, first, m, tr, turns
        m += (Y[q, c[i]] == a2) - (c[i] == a2); c[i] = Y[q, c[i]]
        if L[q] and L[p]: k = (k + 1) % n
        elif not L[q] and not L[p]: k = (k - 1) % n
        turns += p == tp and q != tp; q = p; tot += m
    return q, k, -1, tot, first, m, tr, turns


go = lambda a, q='q0', k=0, fuel=10 ** 11: full(Q, Y, L, a, si[q], k, fuel, xi['a2'], si['r'], si['Tp'])


def structure():
    d = len(S) + len(X); assert len(set(R.values())) == len(R) and not any(p == 'q0' for p, _ in R.values()) and all((E[q] == 'L') == (D[q] == 'R') for q in E)
    print(f'{len(R)} rules, {len(S)} states + {len(X)} symbols = LOCAL DIMENSION {d}; outputs distinct, q0 never an output'); ct.rings(Q, Y, L)
    assert [q for q, x in R if x == 'S1'] == ['r', 'Tp'] and {q for (q, x), (p, y) in R.items() if y == 'S1'} == {'q0', 'Tn'}
    print('S1 is read only by r and Tp, written only by q0 and Tn')
    h = np.zeros((d * d, d * d)); ix = {x: i for i, x in enumerate(list(X) + list(S))}
    for (q, x), (p, y) in R.items():
        a = (q, x) if D[q] == 'R' else (x, q); b = (y, p) if E[p] == 'L' else (p, y); h[ix[b[0]] * d + ix[b[1]], ix[a[0]] * d + ix[a[1]]] += 1
    h += h.T; t = h.reshape(d, d, d, d); l, r = np.einsum('ijkj->ik', t) / d, np.einsum('ijil->jl', t) / d       # partial traces
    var = (np.sum(h * h) / d ** 2 + 2 * np.sum(l * r.T) / d)
    print(f'trace of the two-site term {np.trace(h):g}, norm {max(abs(np.linalg.eigvalsh(h[np.ix_(z, z)])).max() for z in [np.flatnonzero(h.any(0))]):.4f}, tr H^2 / (d^N N) = {var:.4f}'); assert np.trace(h) == 0 and var < 12


def decoding():
    """up to Pl the variant does the same as the checked 54 table when the first cell is a1"""
    S0, X0, si0, xi0, Q0, Y0 = A54; rng = random.Random(2); cnt = {}
    ex = lambda x: {'S1': 'a2', 'a2': 'S1'}.get(x, x); late = ('q0', 'r', 'Tn', 'Tp')       # outside these states the tables agree up to S1 <-> a2
    assert {(q, ex(x)): (p, ex(y)) for (q, x), (p, y) in T54[0].items() if q not in late} == {k: v for k, v in R.items() if k[0] not in late}
    assert all(p not in late or p == 'r' for (q, x), (p, y) in R.items() if q not in late); print('outside q0, r, Tn, Tp the table is the 54 table with S1 and a2 exchanged')
    cases = [['a1'] + list(c) + ['00'] * 6 for c in product(FRESH, repeat=7)]
    for _ in range(100000):
        b, w, s = rng.random(), rng.choice([.2, .4, .6]), rng.choice([.1, .03, .01]); cases.append(['a1'] + rng.choices(FRESH, [.1, w, (.9 - w - s) * (1 - b), (.9 - w - s) * b, s], k=rng.choice([60, 300])) + ['00'] * 12)
    for c in cases:
        a, b = np.array([xi0[x] for x in c]), enc(c)
        u = ct.run(Q0, Y0, L54, a, si0['q0'], 0, 10 ** 8, si0['Pl'], si0['r']); v = ct.run(Q, Y, L, b, si['q0'], 0, 10 ** 8, si['Pl'], si['r'])
        assert S0[u[0]] == S[v[0]] and u[1:] == v[1:] and ['S1'] + [{'S1': 'a2'}.get(X0[x], X0[x]) for x in a[1:]] == [X[x] for x in b], (c, u, v)
        assert not v[4]; z = S[v[0]]; cnt[z] = cnt.get(z, 0) + 1
    print('decoding equals the 54 table:', cnt)


def machine():
    rng = random.Random(5); cnt = {'halting': 0, 'not halting': 0}; turnset = set()
    while cnt['halting'] < 600 or cnt['not halting'] < 100:
        C = [''.join(rng.choice('YN') for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(1, 4))]; v = ''.join(rng.choice('YN') for _ in range(rng.randint(1, 4))); res = sm.ctsh_run(C, v, 3000)
        if res and cnt['halting'] >= 600: continue
        left = rng.choices(['a1', 's0', 's1', 'S'], k=3) + [rng.choice(['c3', 'c4'])] + rng.choices(['a1', 's0', 's1'] + W, k=rng.randint(0, 25)); n1 = left.count('a1')
        c = ['S1'] + left + ['a2'] + rng.choices(['a1', 's0', 's1', 'S'] + W, k=5) + [rng.choice(['m', 'm*'])]; stop = len(left) + 1
        t = ['b']
        for w in reversed(C): t += list(w[::-1].lower()) + ['*']
        for y in t + ['b', 'b'] + list(v.lower()): c += rng.choices(IN, k=rng.randint(0, 2)) + [LET[y]]
        far = len(c); c += rng.choices(FRESH, [.6, .2, .1, .08, .02], k=rng.choice([300, 1000])); a = enc(c); o = [j for j in range(far, len(c)) if c[j] == 'a1']
        q, k, t, tot, f, m, tr, turns = go(a, 'Pl', far); assert t >= 0
        if res: assert S[q] == 'Tn' and k == stop and turns == n1 and a[o[-1]] == xi['a2']; cnt['halting'] += 1; turnset.add(turns)
        else: assert tr < 0 and k == 0 and all(a[j] == xi['a1'] for j in o); cnt['not halting'] += 1
    print(f'machine, flip and turns against tag systems: {cnt}; number of turns = number of a1 left of the first stop cell ({min(turnset)} to {max(turnset)})')


def complete():
    word = {v: k for k, v in ct.CODE.items()}; rng = random.Random(7)
    for v, extra in (('Y', 600), ('Y', 20000), ('Y', 200000), ('N', 200000)):
        u = ''.join(word[LET[y]] for y in ['b', 'b', 'b', v.lower()]) + '111'; c = cd.branch_for(u, random.Random(7)); c += rng.choices(FRESH, [.9, .04, .03, .029, .001], k=extra)
        n1 = c.index('S', c.index('00', 1)); n1 = c[1:n1].count('a1'); a = enc(c); q, k, t, tot, f, m, tr, turns = go(a); J = t + 1; A = c.count('a1'); h = len(c) - extra; f_out = c[h:].count('a1') / len(c)
        avg = (tot + (f + m) / 2) / (J + 1) / len(c)                       # Eq. (S.46): weight 3/2 at both ends
        N = len(c); pred = (N / 2 + turns * N) / J * f_out; assert S[q] == 'Tn' and turns == n1
        assert abs(avg - pred) < .02                             # flip: half of one round; then `turns` rounds with all outer A-cells flipped
        print(f'complete run v={v}, {len(c)} cells: {t:,} steps, {tr:,} before the flip, {turns} turns, ends in {S[q]}; long-time average of the a2 density {avg:.4f}, density of A-cells {A / len(c):.4f}, limit factor (R+1/2)/(R+1) = {(turns + .5) / (turns + 1):.4f}', flush=True)


if __name__ == '__main__': structure(); machine(); complete(); decoding()
