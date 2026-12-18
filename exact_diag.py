"""Exact long-time averages (full diagonalization over all branches) for the 56-level table and a random non-diagonal observable,
independent implementation of the two-site action; starts at the machine phase.   python exact_diag.py <seed>"""
import warnings; warnings.filterwarnings('ignore')
import sys, itertools, random, numpy as np
import ruleset as ct
R4=ct.build()[0]; R,E,D,_=ct.build(turns=True)
# --- symmetry S1<->a2 for everything except q0, r, Tn, Tp
sw={'S1':'a2','a2':'S1'}; s=lambda x:sw.get(x,x)
f=lambda T,g:{(q,g(x)):(p,g(y)) for (q,x),(p,y) in T.items() if q not in('q0','r','Tn','Tp')}
print('56 rules outside q0,r,Tn,Tp = 54 rules with S1<->a2 swapped:', f(R4,s)==f(R,lambda x:x))
print('q0:',R4['q0','a1'],R['q0','a1'],' r differs only by', {k:v for k,v in R.items() if k[0]=='r' and R4.get(k)!=v})
print('states reading S1:',sorted({q for q,x in R if x=='S1'}))
assert len(set(R.values()))==len(R)
S=list(E); X=sorted({x for _,x in R}|{y for _,y in R.values()}); lv=X+S; ix={a:i for i,a in enumerate(lv)}; d=len(lv); print('d',d)
# literal independent 2-site action on site strings (tuple of level names on a ring)
def U(c):
    n=len(c); k=next(i for i,a in enumerate(c) if a in E); q=c[k]
    j=(k+1)%n if D[q]=='R' else (k-1)%n; v=R.get((q,c[j]))
    if v is None: return None
    p,y=v; l,r=(k,j) if D[q]=='R' else (j,k); c=list(c)
    if E[p]=='L': c[l],c[r]=y,p
    else: c[l],c[r]=p,y
    return tuple(c)
rng=np.random.default_rng(int(sys.argv[1])); G=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); A=(G+G.conj().T)/2; A/=np.abs(np.linalg.eigvalsh(A)).max()
al,be,ga=.3,.4,.05; p=(al-ga)/2
phi=dict(zip(['00','s0','s1','S'],np.sqrt(np.array([p,p*(1-be),p*be,ga])/al)))
v1={'a1':np.sqrt(1-al),**{k:np.sqrt(al)*z for k,z in phi.items()}}
v2={ct.SWAP[k]:z for k,z in v1.items()}
vec=lambda v:sum(z*np.eye(d)[ix[k]] for k,z in v.items())
w1,w2=vec(v1),vec(v2); b1,b2=[(w.conj()@A@w).real for w in(w1,w2)]
def start(R_,n,fill): return ('S1',)+('a1',)*R_+('a2','u:begin','00')+tuple(fill)
def orbit(c):
    o=[c]
    while (c:=U(c)) is not None: o.append(c)
    return o
def brute(R_,n):
    br=[(f_,np.prod([v1[a] for a in f_])) for f_ in itertools.product(v1,repeat=n)]
    orb=[orbit(start(R_,n,f_)) for f_,_ in br]; confs=[c for o in orb for c in o]; id={c:i for i,c in enumerate(confs)}; assert len(id)==len(confs)
    m=len(confs); H=np.zeros((m,m))
    for c in confs:
        e=U(c)
        if e is not None: H[id[e],id[c]]+=1;H[id[c],id[e]]+=1
    psi=np.zeros(m)
    for o,(_,z) in zip(orb,br): psi[id[o[0]]]=z
    M=np.zeros((m,m),complex); N=len(confs[0])
    for i in range(N):
        g={}
        for c in confs: g.setdefault(c[:i]+c[i+1:],[]).append(c)
        for l in g.values():
            for a in l:
                for b in l: M[id[a],id[b]]+=A[ix[a[i]],ix[b[i]]]/N
    w,V=np.linalg.eigh(H); co=V.T@psi; avg=0; i=0
    while i<m:
        j=i
        while j<m and w[j]-w[i]<1e-9: j+=1
        q=V[:,i:j]@co[i:j]; avg+=(q@M@q).real; i=j
    return avg,len({len(o) for o in orb}),len(orb[0]),m
def prod(R_,n):
    # track symbol class by running with fill a1 (V e1 -> w1) and a2 outside (-> w2)
    c=start(R_,n,['a1']*n); o=orbit(c); N=len(c); J=len(o); first=N-n
    B=np.eye(d)
    # cell index of each site: remove control
    kk=lambda c:next(i for i,a in enumerate(c) if a in E)
    tag=[i>=first for i in range(N)]; F=[]
    for t,x in enumerate(o):
        k=kk(x)
        if t:
            if k!=k0: tag[k0],tag[k]=tag[k],tag[k0]   # the cell read moves to the old control site
        F.append([ (w1 if a=='a1' else w2) if tag[i] else B[ix[a]] for i,a in enumerate(x)]); k0=k
    F=[np.array(x) for x in F]; dia=np.array([np.einsum('ia,ab,ib->',f,A,f).real/N for f in F])
    W=np.full(J,1/(J+1)); W[0]=W[-1]=1.5/(J+1); r=W@dia
    k=np.arange(1,J+1)*np.pi/(J+1)
    for h in (1,2):   # remaining time-averaged coherences
        for j in range(J-h):
            co=(2/(J+1))**2*np.sum(np.sin(k)**2*np.sin((j+1)*k)*np.sin((j+1+h)*k))
            if abs(co)<1e-13: continue
            ov=np.einsum('ia,ia->i',F[j],F[j+h]); z=np.flatnonzero(abs(ov)<1e-12)
            if len(z)==1:
                i=z[0]; r+=2*co*(np.prod(np.delete(ov,i))*(F[j][i]@A@F[j+h][i])/N).real
            elif len(z)==0: raise Exception
    return r,J
print('b1,b2',b1,b2)
for R_ in (1,2,3):
    for n in (1,2,3):
        if R_==3 and n==3: continue
        a,u,J,m=brute(R_,n); q,J2=prod(R_,n); assert abs(a-q)<1e-8 and J==J2; print(f'R={R_} n={n} dim={m} J={J} equal lengths {u==1}: exact {a:.8f} product formula {q:.8f}',flush=True)
for R_ in (0,1,3,6):
    lim=((b1+b2)/2+R_*b2)/(R_+1)
    for n in (10,30,100,300): q,J=prod(R_,n); assert abs(q-lim)*(R_+4+n)<R_+4; print(f'R={R_} n={n} J={J} avg {q:.6f} limit {lim:.6f} (L+1)*diff {(q-lim)*(R_+4+n):.3f}',flush=True)
