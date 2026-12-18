"""Builds numbers.tex, rules.tex and fig1-3.pdf of the paper from the rule table and the logs of the checks.
usage (from this directory):  python make_assets.py          logs: see README.md"""
import math, os, random, re, sys
from ast import literal_eval
from pathlib import Path
import numpy as np
from scipy.stats import binom
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); os.chdir(HERE.parent)     # ruleset.py is one level up
import ruleset as ct

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.it': 'Arial:italic',
                     'mathtext.rm': 'Arial', 'font.size': 9, 'axes.linewidth': .6, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, INK, GREY = '#257de0', '#eb6834', '#191919', '#8a8a8a'
log = {k: (HERE / 'logs' / f'{k}.log').read_text() for k in ('proof_check', 'thermal_check', 'thermal_exact_1', 'thermal_exact_2', 'thermal_exact_3')}
T54, T56 = ct.build(), ct.build(turns=True); (R, E, D, LET) = T56
N = {}                                                           # macro -> text
num = lambda x: f'{int(x):,}'.replace(',', '{,}')

# ---- rule table (phase 5 is described by the letter assignment only; the machine's own rules are Morita's)
SYM = {'a1': 'a_1', 'a2': 'a_2', 's0': 's_0', 's1': 's_1', 'S': 'S', 'S1': 'S_1', 'm': 'm', 'm*': 'm_*', **{f'c{i}': f'c_{i}' for i in range(1, 5)}, **{w: rf'\mathtt{{{w}}}' for w in ct.W}}
ST = {'q0': 'q_0', 'q0p': "q_0'", 'M': 'M', 'R0': 'R_0', 'R1': 'R_1', 'RS': 'R_S', 'RT': 'R_T', 'I': 'I', 'I2': 'I_2', 'L0': 'L_0', 'L1': 'L_1', 'LS': 'L_S', 'J': 'J', 'J2': 'J_2', 'P': 'P', 'P2': 'P_2',
      'P3': 'P_3', 'P4': 'P_4', 'G': 'G', 'X0': 'X_0', 'X1': 'X_1', 'Y0': 'Y_0', 'Y1': 'Y_1', 'V': 'V_1', 'V2': 'V_2', 'D': 'D', 'Pl': r'P_\ell', 'u:begin': r'\mathsf{begin}', 'r': 'r', 'Tn': 'T_n', 'Tp': 'T_p'}
out = []
for ph, name in (('1 start', 'Start'), ('2 count', 'Count'), ('3 test', 'Test'), ('4 decode', 'Decode'), ('6 flip', 'Flip'), ('7 turns', 'Turns')):
    out.append(rf'\multicolumn{{4}}{{l}}{{\textit{{Phase {ph[0]}: {name}}}}}\\')
    for q in E:
        if ct.PHASE[q] != ph: continue
        same = [x for (p, x), v in R.items() if p == q and v == (q, x)]; rest = [(x, *v) for (p, x), v in R.items() if p == q and v != (q, x)]
        out.append(f"${ST[q]}$ & {'right' if D[q] == 'R' else 'left'} & {' '.join(f'${SYM[x]}$' for x in same) or '--'} & " +
                   '; '.join(rf'${SYM[x]}\to {SYM[y]}$, ${ST[p]}$' for x, p, y in rest) + r'\\')
(HERE / 'rules.tex').write_text('\n'.join(out) + '\n')
assert LET == {'b': '00', 'y': '01', 'n': '10', '*': '11', '$': 'c1', 'nd': 'c2', 'y1': 'c3', 'n1': 'c4'}            # printed in the text
assert {k: v[1] for k, v in R.items() if v[0] == 'r' and k[0] != 'r'} == {('u:begin', '00'): 'm', ('u:case_y_1', '00'): 'm*'}
for tag, T in (('A', T54), ('B', T56)): N['rules' + tag] = len(T[0]); N['states' + tag] = len(T[1]); N['dim' + tag] = len(T[1]) + 16
N['machineRules'] = sum(q.startswith('u:') for q, _ in R); N['rulesPrinted'] = len(R) - N['machineRules']; N['sharedStates'] = sum(not q.startswith('u:') for q in T54[1])

# ---- numbers from the logs
def grab(k, pat): m = re.search(pat, log[k]); assert m, pat; return m.groups()
(N['ringTwo'],), (N['ringThree'],) = (map(num, grab('thermal_check', rf'rings with {n} cells: (\d+) mapped')) for n in (2, 3))
N['energyVar'], = grab('thermal_check', r'\(d\^N N\) = ([\d.]+)')
cnt = [literal_eval(x) for x in re.findall(r'lemma 1, [^{]*(\{.*\})', log['proof_check'])]; assert sum(cnt[0].values()) == 5 ** 8 and sum(cnt[1].values()) == 100000
N['exAll'], N['exOut'], N['rdAll'], N['rdOut'], N['rdPl'], N['exD'], N['rdD'] = num(5 ** 8), num(cnt[0]['work space']), num(100000), num(cnt[1]['work space']), num(cnt[1]['Pl']), num(cnt[0]['D']), num(cnt[1]['D'])
N['tagAll'], = map(num, grab('proof_check', r'lemma 3, ([\d]),000')); tg = literal_eval(grab('proof_check', r'tag systems: (\{.*\})')[0]); N['tagAll'] = num(sum(tg.values())); N['tagHalt'], N['tagNull'], N['tagRun'] = num(tg['halt']), num(tg['null']), num(tg[None])
N['ringHalt'], N['ringRun'] = grab('thermal_check', r"'halting': (\d+), 'not halting': (\d+)"); N['decEq'] = num(sum(literal_eval(grab('thermal_check', r'equals the 54 table: (\{.*\})')[0]).values()))
N['interf'], N['interfBound'] = grab('proof_check', r'160 outer cells.*?between branches ([\d.]+) <= (\d+)')
N['edMax'] = num(max(int(x) for k in '123' for x in re.findall(r'dim=(\d+)', log['thermal_exact_' + k])))
runs = re.findall(r'complete run v=(\w), (\d+) cells: ([\d,]+) steps, ([\d,]+) before the flip, (\d+) turns.*?density ([\d.]+), density of A-cells ([\d.]+)', log['thermal_check']); assert len(runs) == 4
(HERE / 'runs.tex').write_text('\n'.join(f"{v} & {num(c)} & {num(s.replace(',', ''))} & {num(b.replace(',', ''))} & {t} & {float(a):.3f} & {float(f):.3f} & {float(a) / float(f):.3f}\\\\" for v, c, s, b, t, a, f in runs) + '\n')

# ---- Fig. 1: one complete run of the 56-level rule set on a small ring
def trace(T, c, fuel=10 ** 6):
    """list of (position of the control, state, changes): cells stay put, the control moves between them"""
    R, E, D, _ = T; c = list(c); n = len(c); q, k, pos = 'q0', 0, 0; o = [(pos, q, None)]
    while True:
        i = k if D[q] == 'R' else (k - 1) % n; v = R.get((q, c[i]))
        if v is None: return o, c
        p, y = v; ch = (i, c[i], y) if y != c[i] else None; c[i] = y
        if D[q] == 'R' and D[p] == 'R': k = (k + 1) % n; pos += 1
        elif D[q] == 'L' and D[p] == 'L': k = (k - 1) % n; pos -= 1
        q = p; o.append((pos, q, ch)); assert len(o) < fuel
rng = random.Random(3)                                            # u = 01111, one blank: the machine halts at once.  32 samples, 15 of them s1, stop cell after the 18th
smp = ['s1'] * 15 + ['s0'] * 17; rng.shuffle(smp); smp.insert(18, 'S'); cells = ['a1', 'a1', '00']
for j, x in enumerate(smp): cells += ['00'] * (j in (1, 2, 4, 6, 8, 11, 26)) + ['a1'] * (j in (0, 3, 7, 10, 13, 16, 20, 24, 29)) + [x]
cells += ['00', 'a1', '00'] + rng.choices(ct.FRESH, [.86, .05, .04, .04, .01], k=26)
o, end = trace(T56, cells); n = len(cells); t0 = {}; ph = [ct.PHASE[q] for _, q, _ in o]
assert o[-1][1] == 'Tn' and any(q == 'u:begin' for _, q, _ in o); turns = sum(a[1] != 'Tp' and b[1] == 'Tp' for a, b in zip(o, o[1:])); org = cells.index('00', 1); stop = cells.index('S', org); assert turns == cells[1:stop].count('a1')
N['figCells'], N['figTurns'], N['figSteps'] = n, turns, num(len(o) - 1)
fig, ax = plt.subplots(figsize=(7.0, 2.75)); tone = {'a1': '#cce3fd', 'a2': ORANGE}; J = len(o)
hist = [[(0, x)] for x in cells]
for t, (_, _, ch) in enumerate(o):
    if ch: hist[ch[0]].append((t, ch[2]))
for i, h in enumerate(hist):
    for (a, x), (b, _) in zip(h, h[1:] + [(J, None)]):
        if cells[i] == 'a1': ax.broken_barh([(a, b - a)], (i + .06, .88), fc=tone.get(x, '#d9d9d9'), lw=0)
pos = np.array([p for p, _, _ in o]); seg = np.split(np.arange(J), np.flatnonzero(np.diff(pos // n)) + 1)
for s in seg: ax.plot(s, pos[s] % n, color=INK, lw=.7)
edge = lambda f: next(i for i, p in enumerate(ph) if f(p)); b = [0, edge(lambda p: p[0] >= '3'), edge(lambda p: p[0] >= '5'), J]
for x in b[1:-1] + [edge(lambda p: p[0] >= '7')]: ax.axvline(x, color=GREY, lw=.6, ls=':')
for a, e, s in zip(b, b[1:], ('start, count', 'count, test, decode', f'machine, flip, {turns} turns')): ax.text((a + e) / 2, n + .8, s, ha='center', va='bottom', fontsize=9)
ax.set(xlim=(0, J), ylim=(0, n), xlabel='applications of $U$', ylabel='cell'); ax.set_yticks([org + .5, stop + .5, n - .5], ['origin', 'stop', str(n)])
fig.tight_layout(pad=.3); fig.savefig(HERE / 'fig1.pdf'); plt.close(fig)

# ---- Fig. 2: failure probability of the decoding
def p_fail(u, g, al=.7):
    """probability of a first stop cell, a window 2^K too short, or a wrong frequency (everything except the work space event); and the bound of Lemma 2"""
    l, U = len(u), int(u, 2); be = (U + .5) / 2 ** l; G = 2 * g / (al + g); ex = g
    for K in range(60):
        pk = (1 - G) ** (2. ** (K - 1)) - (1 - G) ** (2. ** K) if K else G; h = 2. ** (K - l)
        ex += (1 - g) * pk * (1 if K < l else 1 - binom.cdf((U + 1) * h - 1, 2 ** K, be) + binom.cdf(U * h - 1, 2 ** K, be))
    return ex, min(1, min(g + (2 * g / al) * 2 ** (k - 1) + 2 * math.exp(-2. ** (k - 2 * l - 1)) + 2 * math.exp(-2. ** (k - 4)) for k in range(max(5, l), 50)))
sims = re.findall(r'lemma 2, u=(\d+) gamma=(\S+): .*?event ([\d.]+) / .*?bound ([\d.]+).*?simulation ([\d.]+) ± ([\d.]+)', log['proof_check']); assert len(sims) == 6
fig, ax = plt.subplots(figsize=(3.4, 2.55)); gs = np.logspace(-8, -1.5, 80)
for u, col, mk, (tx, ty) in (('111', BLUE, 'o', (1.1e-6, 1.6e-5)), ('10111', ORANGE, 's', (1.6e-8, 2.2e-2))):
    v = np.array([p_fail(u, g) for g in gs]); ax.loglog(gs, v[:, 0], color=col, lw=1.6); ax.loglog(gs, v[:, 1], color=col, lw=1.2, ls='--')
    for (w, g, ex, bd, mean, sd) in sims:
        if w != u: continue
        e2, b2 = p_fail(u, float(g)); assert abs(e2 - float(ex)) < 2e-5 and (abs(b2 - float(bd)) < 2e-3), (e2, ex, b2, bd)
        m, s = float(mean), float(sd); ax.errorbar(float(g), m, yerr=[[min(s, .8 * m)], [s]], fmt=mk, ms=4.5, color=col, mec='white', mew=.6, lw=.9, zorder=5)
    ax.text(tx, ty, f'$u$ = {u}', fontsize=9)
ax.plot([], [], color=GREY, lw=1.2, ls='--', label='bound, Lemma 2'); ax.plot([], [], color=GREY, lw=1.6, label='computed'); ax.plot([], [], 'o', color=GREY, ms=4.5, label='simulation')
ax.legend(loc='lower right', fontsize=8, handlelength=1.6, borderaxespad=0); ax.set(xlabel=r'weight $\gamma$ of the stop cells', ylabel='failure probability', ylim=(1e-5, 1.5), xlim=(1e-8, 10 ** -1.5))
fig.tight_layout(pad=.3); fig.savefig(HERE / 'fig2.pdf'); plt.close(fig)
for k, (u, g) in {'pfA': ('111', 1e-4), 'pfB': ('10111', 1e-4), 'pfC': ('10111', 1e-8)}.items(): e, bb = p_fail(u, g); N[k], N[k + 'bd'] = (f'{e:.3f}', f'{bb:.2f}') if g == 1e-4 else (rf'{e * 1e5:.1f}\times10^{{-5}}', rf'{bb * 1e4:.1f}\times10^{{-4}}')

# ---- Fig. 3: (a) fraction of flipped A-cells along one run, 54 and 56 levels; (b) normalized long-time average against system size
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={'width_ratios': [1, 1.1]})
long = cells + random.Random(5).choices(ct.FRESH, [.9, .04, .03, .029, .001], k=30000)
for T, col, lab in ((T54, GREY, 'table without turns (54)'), (T56, BLUE, 'table with turns (56)')):
    o, _ = trace(T, long); A = {i for i, x in enumerate(long) if x == 'a1'}; f = np.cumsum([0 if not ch or ch[0] not in A else (ch[2] == 'a2') - (ch[1] == 'a2') for _, _, ch in o]) / len(A)
    w = np.ones(len(f)); w[[0, -1]] = 1.5; av = (w * f).sum() / (len(f) + 1); a.plot(np.arange(len(f)) / len(long), f, color=col, lw=2.4 if T is T54 else 1.4, zorder=2 if T is T54 else 3)
    if T is T54: a.plot(len(f) / len(long), f[-1], 'o', color=col, ms=6, zorder=2)
    N['avA' if T is T54 else 'avB'] = f'{av:.3f}'; end_x = len(f) / len(long)
    a.annotate(f'{lab}\naverage {av:.2f}', *(((1.2, .95), (2.6, .2)) if T is T54 else ((4.2, 1.0), (2.9, .62))), fontsize=9, arrowprops=dict(arrowstyle='-', lw=.6, color=GREY))
N['longCells'] = num(len(long))
a.set(xlabel='applications of $U$ / number of cells', ylabel=r'fraction of flipped $A$ cells', ylim=(0, 1.08), xlim=(0, end_x)); a.text(-.17, .98, '(a)', transform=a.transAxes)
val = {}
for k in '123':
    t = log['thermal_exact_' + k]; b1, b2 = map(float, re.search(r'b1,b2 (\S+) (\S+)', t).groups())
    for r, n_, x in re.findall(r'R=(\d+) n=(\d+) J=\d+ avg (\S+)', t): val.setdefault((int(r), int(n_)), []).append((float(x) - b1) / (b2 - b1))
assert len(val) == 16 and all(len(v) == 3 for v in val.values())
shade = {0: '#9dc8f7', 1: '#519ced', 3: '#1b64be', 6: '#0e3d7e'}
for r in shade:
    ns = [10, 30, 100, 300]; m = [np.mean(val[r, x]) for x in ns]; s = [np.std(val[r, x], ddof=1) for x in ns]
    b.errorbar(ns, m, yerr=s, color=shade[r], marker='osD^'[list(shade).index(r)], ms=4.5, mec='white', mew=.5, lw=1.2, capsize=1.5); lim = (r + .5) / (r + 1); b.plot([300, 560], [lim, lim], color=shade[r], lw=1.2, ls=':')
    b.text(600, lim, f'$\\nu$ = {r}', va='center', fontsize=9)
b.axhline(1, color=GREY, lw=.6); b.set(xscale='log', xlabel='number of outer cells', ylabel='normalized average', xlim=(8, 560)); b.set_xticks([10, 30, 100, 300], ['10', '30', '100', '300']); b.minorticks_off(); b.text(-.15, .98, '(b)', transform=b.transAxes)
fig.tight_layout(pad=.3, w_pad=1.2); fig.savefig(HERE / 'fig3.pdf'); plt.close(fig)
for r, k in ((0, 'limA'), (6, 'limD')): N[k] = f'{np.mean(val[r, 300]):.3f}\\pm{np.std(val[r, 300], ddof=1):.3f}'

(HERE / 'numbers.tex').write_text(''.join(rf'\newcommand{{\{k}}}{{\ensuremath{{{v}}}}}' + '\n' for k, v in N.items()))
print(N)
