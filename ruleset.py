"""Rule tables with local dimension 54 (build()) and 56 (build(turns=True)).   python ruleset.py table [turns]
One control on a ring of cells.  A rule (q, x) -> (q2, y) rewrites one cell next to the control; every state has a fixed entry
side and a fixed reading side, so each rule acts on two neighbouring sites.  Cell symbols:
  fresh (product initial state)  a1 A-cell | 00 work cell | s0 s1 sample cells | S stop cell
  a2        flipped A-cell
  01 10 11  work cell = (digit of C, digit of N); after decoding 00 01 10 11 = b y n * on the tape of the universal machine
  S1        the stop cell that was seen first
  m m*      markers: on the origin (before / after the first stop cell) and on the sample being counted (bit 0 / 1)
  c1..c4    three uses in three successive phases, see HOLD, TREE, LETTER"""
import random, sys
from itertools import product
import numpy as np, numba as nb
from tagsys import load

FRESH = ['a1', '00', 's0', 's1', 'S']; IN = ['a1', 's0', 's1', 'S']; W = ['00', '01', '10', '11']; PAST = IN + ['S1']
MARK = {0: 'm', 1: 'm*'}                                         # sample marker by bit, origin marker by flag
HOLD = {(0, 0): 'c1', (0, 1): 'c2', (1, 0): 'c3', (1, 1): 'c4'}  # origin while a bit waits: (flag, bit)
TREE = {'': 'c1', '0': 'c2', '1': 'c3', '11': 'c4'}              # decoder: code word read so far
CODE = {'00': '11', '01': '00', '10': '01', '110': '10', '111': 'END'}   # code word -> work-cell symbol (* b y n)
LETTER = {'b': '00', 'y': '01', 'n': '10', '*': '11', '$': 'c1'}         # universal machine; its other letters take c2, c3, c4
SWAP = {'a1': 'a2', '00': '01', '01': '00', 's0': '10', '10': 's0', 's1': '11', '11': 's1', 'S': 'c1', 'c1': 'S'}
PHASE = {}                                                       # state -> phase, for the printed table


def build(name='10-8', turns=False):
    """turns=True: variant for thermalization (two more states).  After the flip the control goes round the ring once per a1 cell left
    of the first stop cell.  S1 is then used for the label of these turns only, the first stop cell is written a2, q0 accepts a1 only."""
    seen = 'a2' if turns else 'S1'; PAST = IN + [seen]
    R, E, D = {}, {}, {}                                         # rules, entry side, reading side
    def right(ph, *qs):                                          # right-movers: entered from the left, read right
        for q in qs: E[q], D[q], PHASE[q] = 'L', 'R', ph
    def left(ph, *qs):
        for q in qs: E[q], D[q], PHASE[q] = 'R', 'L', ph
    def rule(q, x, q2, y): assert (q, x) not in R, (q, x); R[q, x] = (q2, y)
    def skip(q, xs):
        for x in xs: rule(q, x, q, x)
    # 1 start: label the first cell, put the origin on the first work cell.  (q0, S) has no rule: probability gamma
    right('1 start', 'q0', 'q0p')
    for x, y in [('a1', 'S1')] if turns else (('a1', 'a2'), ('00', 'S1'), ('s0', 'm'), ('s1', 'm*')): rule('q0', x, 'q0p', y)
    skip('q0p', IN); rule('q0p', '00', 'M', MARK[0])
    # 2 count: each sample with bit b adds 1 to C and b to N
    right('2 count', 'M', 'R0', 'R1', 'RS', 'RT', 'I', 'I2'); left('2 count', 'L0', 'L1', 'LS', 'J', 'J2')
    skip('M', ['a1'] + W)
    for b in (0, 1):
        rule('M', f's{b}', f'L{b}', MARK[b]); skip(f'L{b}', PAST + W); skip(f'R{b}', PAST + W); rule(f'R{b}', MARK[b], 'M', f's{b}')
        for f in (0, 1): rule(f'L{b}', MARK[f], 'I', HOLD[f, b])
    rule('M', 'S', 'LS', 'c1'); skip('LS', PAST + W); rule('LS', 'm', 'RS', 'm*'); rule('LS', 'm*', 'RT', 'm*')
    for q, y in (('RS', seen), ('RT', 'S')): skip(q, PAST + W); rule(q, 'c1', 'M', y)
    for q in ('I', 'J', 'I2', 'J2'): skip(q, PAST + ['m', 'm*'])
    for d in '01':                                               # I: carry on C, J: return; I2, J2: the same on N
        rule('I', '1' + d, 'I', '0' + d); rule('I', '0' + d, 'J', '1' + d); rule('J', '0' + d, 'J', '0' + d)
        rule('I2', d + '1', 'I2', d + '0'); rule('I2', d + '0', 'J2', d + '1'); rule('J2', d + '0', 'J2', d + '0')
    for f in (0, 1):
        rule('J', HOLD[f, 1], 'I2', HOLD[f, 1])
        for q, b in (('J', 0), ('J2', 1)): rule(q, HOLD[f, b], *(('P', HOLD[1, b]) if f else (f'R{b}', MARK[0])))
    # 3 test (only after a stop cell): is C a power of two?
    right('3 test', 'P', 'P2'); left('3 test', 'P3', 'P4')
    for q in ('P', 'P2', 'P3', 'P4'): skip(q, PAST + ['00', '01'] + (['m', 'm*'] if q in ('P', 'P4') else []))
    for x in ('10', '11'): rule('P', x, 'P2', x); rule('P2', x, 'P3', x); rule('P3', x, 'P4', x)
    for b in (0, 1): rule('P4', HOLD[1, b], f'R{b}', MARK[1]); rule('P2', MARK[b], 'G', MARK[b])
    # 4 decode: digits of N below the single 1 of C, most significant first, into the work cells behind the frontier
    right('4 decode', 'G', 'X0', 'X1', 'Y0', 'Y1'); left('4 decode', 'V', 'V2', 'D', 'Pl')
    skip('G', IN); rule('G', '00', 'V', TREE[''])
    skip('V', IN + W); skip('V2', PAST + ['00', '01']); skip('D', PAST)
    for b in (0, 1): rule('V', MARK[b], 'V2', MARK[b])
    for d in '01':
        rule('V2', '1' + d, 'D', '0' + d); rule('D', '0' + d, 'X' + d, '1' + d); skip('X' + d, PAST + ['00', '01']); skip('Y' + d, IN + W)
        for b in (0, 1): rule('X' + d, MARK[b], 'Y' + d, MARK[b])
        for w, c in TREE.items():
            if w + d in TREE: rule('Y' + d, c, 'V', TREE[w + d])
            elif CODE[w + d] == 'END': rule('Y' + d, c, 'Pl', '00')
            else: rule('Y' + d, c, 'G', CODE[w + d])
    skip('Pl', IN + ['01', '10']); rule('Pl', '00', 'u:begin', LETTER['$'])     # the blank before the string becomes $
    # 5 universal reversible machine on the work cells
    U = load(name); into = {}; letters = dict(LETTER)
    for w, d, q in U.values():
        if d != 'Z': assert into.setdefault(q, d) == d
        if w not in letters: letters[w] = f'c{len(letters) - 3}'
    assert len(letters) <= 8 and into['begin'] == 'R'
    for q in sorted(into): (right if into[q] == 'R' else left)('5 machine', 'u:' + q); skip('u:' + q, IN)
    halt = iter(('m', 'm*'))
    for (p, s), (w, d, q) in sorted(U.items()): rule('u:' + p, letters[s], *(('r', next(halt)) if d == 'Z' else ('u:' + q, letters[w])))
    # 6 flip: one turn of exchanges, ends at the label of the first cell
    right('6 flip', 'r')
    for x in FRESH + W[1:] + ['c1', 'c2', 'c3', 'c4']: rule('r', x, 'r', SWAP.get(x, x))
    if turns:                                                    # 7 turns: Tp goes round, Tn moves the label S1 to the next a1
        right('7 turns', 'Tn', 'Tp'); rule('r', 'S1', 'Tn', 'm'); rule('Tp', 'S1', 'Tn', 'a2'); rule('Tn', 'a1', 'Tp', 'S1')
        skip('Tp', [x for x in FRESH + W[1:] + ['a2', 'm', 'm*', 'c1', 'c2', 'c3', 'c4']]); skip('Tn', IN[1:] + W + ['c3', 'c4'])
    return R, E, D, letters


def arrays(R, E):
    S = list(E); X = sorted({x for _, x in R} | {y for _, y in R.values()}); si = {q: i for i, q in enumerate(S)}; xi = {x: i for i, x in enumerate(X)}
    Q = -np.ones((len(S), len(X)), np.int64); Y = Q.copy()
    for (q, x), (p, y) in R.items(): Q[si[q], xi[x]], Y[si[q], xi[x]] = si[p], xi[y]
    return S, X, si, xi, Q, Y


@nb.njit
def run(Q, Y, L, c, q, k, fuel, until, watch):
    """returns state, position, steps, no rule applies, state `watch` was visited"""
    n = len(c); hit = False
    for t in range(fuel):
        hit |= q == watch
        if q == until: return q, k, t, False, hit
        i = k if L[q] else (k - 1) % n; p = Q[q, c[i]]
        if p < 0: return q, k, t, True, hit
        c[i] = Y[q, c[i]]
        if L[q] and L[p]: k = (k + 1) % n
        elif not L[q] and not L[p]: k = (k - 1) % n
        q = p
    return q, k, fuel, False, hit


def rings(Q, Y, L):
    ns, nx = Q.shape
    for n in (2, 3):                                             # literal action on every ring
        seen = set(); cnt = 0
        for q in range(ns):
            for c in product(range(nx), repeat=n):
                i = 0 if L[q] else n - 1; p = Q[q, c[i]]
                if p < 0: continue
                e = c[:i] + (int(Y[q, c[i]]),) + c[i + 1:]; mv = 0; cnt += 1
                if L[q] and L[p]: e, mv = e[1:] + e[:1], 1
                elif not L[q] and not L[p]: e, mv = e[-1:] + e[:-1], -1
                for a in range(n + 1): key = ((a + mv) % (n + 1), int(p), e); assert key not in seen; seen.add(key)
        print(f'rings with {n} cells: {cnt} mapped configurations, no collision')


def document(name='10-8', turns=False):
    """the rules of phases 1-4 and 6 as Markdown tables, generated from build() so that text and checked table cannot differ"""
    R, E, D, letters = build(name, turns); out = []
    for ph in ('1 start', '2 count', '3 test', '4 decode', '6 flip') + (('7 turns',) if turns else ()):
        out += [f'\n### {ph}\n', '| state | reads | passes unchanged | other rules: cell read → cell written, next state |', '|---|---|---|---|']
        for q in E:
            if PHASE[q] != ph: continue
            same = [x for (p, x), v in R.items() if p == q and v == (q, x)]
            rest = [f'`{x}` → `{y}`, {p2}' for (p, x), (p2, y) in R.items() if p == q and (p2, y) != (q, x)]
            out.append(f"| {q} | {'right' if D[q] == 'R' else 'left'} | {' '.join(f'`{x}`' for x in same) or '–'} | {'; '.join(rest) or '–'} |")
    return '\n'.join(out)


if __name__ == '__main__' and sys.argv[1:2] == ['table']: print(document(turns=sys.argv[2:] == ['turns']))
