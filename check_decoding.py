"""Numerical checks of the decoder, the failure bound, the universal machine and the interference bound (54-level table).   python check_decoding.py"""
import math, random, warnings
from itertools import product
import numpy as np
from scipy.stats import binom, nbinom
import ruleset as ct, tagsys as sm
from tagsys import load

warnings.filterwarnings('ignore', message='.*encountered in matmul')    # spurious flags of the Accelerate BLAS; results are asserted below
R, E, D, LET = ct.build('10-8'); S, X, si, xi, Q, Y = ct.arrays(R, E); LR = np.array([int(D[q] == 'R') for q in S])
CODE, IN, W, FRESH = ct.CODE, ct.IN, ct.W, ct.FRESH


def predict(c):
    """Lemma 1: state in which the run stops (or Pl) and decoded work cells, or None if the work space condition fails."""
    if c[0] == 'S': return 'q0', None
    if '00' not in c[1:]: return 'q0p', None
    o = c.index('00', 1); n = N = w = 0; seen = False
    for x in c[o + 1:]:
        w += x == '00'; seen |= x == 'S'
        if x in ('s0', 's1'):
            n += 1; N += x == 's1'
            if seen:
                K = (n - 1).bit_length()                          # least K with 2^K >= n
                if w < K + 1: return None
                if n == 1 << K: break
    else: return 'M', None
    out, cur = [], ''
    for d in (format(N, f'0{K}b')[-K:] if K else ''):
        cur += d
        if cur in CODE:
            if CODE[cur] == 'END': return 'Pl', out
            out.append(CODE[cur]); cur = ''
    return 'D', None


def decoder(c):
    a = np.array([xi[x] for x in c]); q, k, t, dead, hit = ct.run(Q, Y, LR, a, si['q0'], 0, 10 ** 12, si['Pl'], si['r'])
    assert dead or S[q] == 'Pl'; return S[q], [X[i] for i in a]


def same(c):
    p = predict(c)
    if p is None: return 'work space'
    q, b = decoder(c); assert q == p[0], (c, p, q)
    assert [x == 'a1' for x in b[1:]] == [x == 'a1' for x in c[1:]]
    if q == 'Pl':
        m = max(j for j, x in enumerate(b) if x in ('m', 'm*')); got = [x for x in b[m + 1:] if x not in IN]
        assert got[:len(p[1])] == p[1] and set(got[len(p[1]):]) <= {'00'}
        assert not {'a2', 'S1'} & set(b[m + 1:])
        for j in range(m + 1, len(b)): assert b[j] == c[j] or c[j] == '00'
    return q


def lemma1():
    cnt = {}
    for c in product(FRESH, repeat=8): z = same(list(c) + ['00'] * 6); cnt[z] = cnt.get(z, 0) + 1
    print('lemma 1, all 5^8 first cells + blank tail:', cnt)
    rng = random.Random(1); cnt = {}
    for _ in range(100000):
        b, w, s = rng.random(), rng.choice([.2, .4, .6]), rng.choice([.1, .03, .01]); p = [.1, w, (.9 - w - s) * (1 - b), (.9 - w - s) * b, s]
        z = same(rng.choices(FRESH, p, k=rng.choice([60, 300, 1200])) + ['00'] * 12); cnt[z] = cnt.get(z, 0) + 1
    print('lemma 1, 100,000 random branches:', cnt)


def lemma2():
    """failure probability: exact sum without the work space event, bound, simulation (p_work = p_sample = (alpha - gamma)/2)"""
    al = .7
    for u, gs in (('111', (1e-2, 1e-3, 1e-4)), ('10111', (1e-2, 1e-3, 1e-4, 1e-6, 1e-8))):
        l = len(u); U = int(u, 2); be = (U + .5) / 2 ** l
        for g in gs:
            G = 2 * g / (al + g); ex = up = g                        # ex: without the work space event; up: with it (union bound)
            for K in range(60):
                pk = (1 - G) ** (2 ** (K - 1)) - (1 - G) ** (2 ** K) if K else G; h = 2. ** (K - l); bad = 1.
                if K >= l: bad = 1 - binom.cdf((U + 1) * h - 1, 2 ** K, be) + binom.cdf(U * h - 1, 2 ** K, be)
                ex += (1 - g) * pk * bad; up += (1 - g) * pk * min(1, bad + nbinom.cdf(K, 2 ** max(K - 1, 0) + 1, .5))
            bd, K0 = min((g + G * 2 ** (k - 1) + 2 * math.exp(-2. ** (k - 2 * l - 1)) + 2 * math.exp(-2. ** (k - 4)), k) for k in range(max(5, l), 50))
            assert ex <= up <= min(bd, 1)
            sim = ''
            if g >= 1e-4:
                f = []; want = [ct.CODE['10']] if l == 5 else []
                for seed in range(5):
                    r = np.random.default_rng(seed); B = 200 if g > 1e-4 else 30; bad = 0; ps = (al - g) / 2
                    for _ in range(B):
                        c = [FRESH[i] for i in r.choice(5, size=int(20 / g), p=[1 - al, ps, ps * (1 - be), ps * be, g])]
                        q, b = decoder(c); good = q == 'Pl'
                        if good: m = max(j for j, x in enumerate(b) if x in ('m', 'm*')); got = [x for x in b[m + 1:] if x not in IN]; good = got[:len(want)] == want and set(got[len(want):]) <= {'00'}
                        bad += not good
                    f.append(bad / B)
                sim = f'simulation {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f} (5 seeds of {B})'
            print(f'lemma 2, u={u} gamma={g:g}: exact without / at most with the work space event {ex:.5f} / {up:.5f}, bound {min(bd, 1):.5f} at K0={K0}; {sim}', flush=True)


def lemma3():
    """the leftmost blank is read only in copy_start and never rewritten; halting agrees with the tag system"""
    U = load('10-8'); rng = random.Random(3); cnt = {}
    for _ in range(3000):
        C = [''.join(rng.choice('YN') for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(0, 4))]; v = ''.join(rng.choice('YN') for _ in range(rng.randint(1, 5)))
        t = sm.urtm_tape(C, v); h = len(t) - len(v); t[h - 1] = '$'; t = ['*' if x == 's' else x for x in t]; q = 'begin'; res = None
        for _ in range(200000):
            if h == len(t): t.append('b')
            assert h > 0 or (q, t[0]) == ('copy_start', 'b')
            w, d, p = U[q, t[h]]; t[h] = w
            if d == 'Z': res = p; break
            h += 1 if d == 'R' else -1; q = p
        ref = sm.ctsh_run(C, v, 30 if res is None else 10 ** 5); assert {'halt': 'HALT', 'null': 'NULL', None: None}[res] == ref, (C, v, res, ref)
        cnt[res] = cnt.get(res, 0) + 1
    print('lemma 3, 3,000 tag systems:', cnt)


def lemma4():
    """exact matrix elements between branches for a random observable; machine + flip only, empty string: halts at once, c = 4 region cells"""
    rng = np.random.default_rng(4); d = 54; loc = {x: i for i, x in enumerate(X)}; st = {q: len(X) + i for i, q in enumerate(S)}; assert len(loc) + len(st) == d
    H = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); A = H + H.conj().T; A /= np.linalg.norm(A, 2)
    al, ga, be = .3, .05, .4; amp = np.sqrt([1 - al, (al - ga) / 2, (al - ga) / 2 * (1 - be), (al - ga) / 2 * be, ga])
    e = np.eye(d); v1 = sum(a * e[loc[x]] for a, x in zip(amp, FRESH)); v2 = sum(a * e[loc[ct.SWAP[x]]] for a, x in zip(amp, FRESH)); assert abs(v1 @ v2) < 1e-14
    b1, b2 = (v1 @ A @ v1).real, (v2 @ A @ v2).real
    f1, f2 = (v1 - amp[0] * e[loc['a1']]) / math.sqrt(al), (v2 - amp[0] * e[loc['a2']]) / math.sqrt(al)          # V as a rotation in two planes
    V = np.eye(d)
    for x, f, v in ((e[loc['a1']], f1, v1), (e[loc['a2']], f2, v2)): w = -math.sqrt(al) * x + amp[0] * f; V += np.outer(v - x, x) + np.outer(w - f, f)
    assert np.allclose(V @ V.T, np.eye(d)) and np.linalg.norm(V - np.eye(d), 2) <= math.sqrt(2 * al)
    c, branches = 4, []
    for y in product(FRESH, repeat=c):
        if '00' in y: branches.append(y)                          # machine head finds a blank inside the region: string empty, halts
    pick = [branches[i] for i in rng.choice(len(branches), 40, replace=False)]; wt = np.array([np.prod([amp[FRESH.index(x)] for x in y]) for y in pick]); wt /= np.linalg.norm(wt)
    for n in (20, 40, 80, 160):
        orb = []
        for y in pick:
            z = list(y); k = 0; q = 'u:begin'; o = []
            while True:                                           # site vectors: region cells + control (as a list of local indices), then number of flipped outer cells
                o.append((tuple(z), k, q, 0))
                if k == c: break
                q, z[k] = R[q, z[k]]; k += 1
            o += [(tuple(z), c + j, 'r', j) for j in range(1, n + 1)]; orb.append(o)
        N = n + c + 1
        def el(s, t):                                             # <s| (1/N) sum_i A_i |t>, s and t product vectors
            if s[1] != t[1]: return 0.                            # controls on different sites: two orthogonal factors
            a = [loc[x] for x in s[0]] + [st[s[2]]]; b = [loc[x] for x in t[0]] + [st[t[2]]]; df = [i for i in range(len(a)) if a[i] != b[i]]
            if len(df) > 1: return 0.
            if df: return A[a[df[0]], b[df[0]]] / N
            return (sum(A[i, i].real for i in a) + s[3] * b2 + (n - s[3]) * b1) / N
        tot = 0.; worst = 0.
        for i, o in enumerate(orb):
            J = len(o); j = np.arange(1, J + 1); T = np.sin(np.outer(j, j) * np.pi / (J + 1)) * math.sqrt(2 / (J + 1))
            for m, p in enumerate(orb):                           # all J equal here, hence all energies resonant: the worst case for interference
                M = np.array([[el(s, t) for t in p] for s in o]) if n <= 40 else None
                if M is None:
                    M = np.zeros((J, J), complex)
                    for a, s in enumerate(o):
                        for b in range(max(0, a - 1), min(J, a + 2)): M[a, b] = el(s, p[b])
                tot += wt[i] * wt[m] * np.sum(T[0] ** 2 * np.diag(T @ M @ T)).real
                if i != m: worst = max(worst, np.linalg.norm(M, 2) * N)
        print(f'lemma 4, {len(pick)} branches, {n} outer cells: long-time average {tot:.5f}, (b1+b2)/2 = {(b1 + b2) / 2:.5f}, L*difference {N * (tot - (b1 + b2) / 2):.3f}; largest N*||M|| between branches {worst:.3f} <= {c + 2}'); assert worst <= c + 2


if __name__ == '__main__': lemma3(); lemma4(); lemma1(); lemma2()
