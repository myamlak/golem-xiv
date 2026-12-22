"""Random, exactly solvable model molecules: statistical test of the reference-system functional (B) instead of a few chosen molecules.
Every model: sites = atoms, 1 or 2 orbitals per site, random hopping, random site energies, random on-site U (site dependent), Hund J, density-density V between sites.
Exact ground-state singlet energy by full CI; functional evaluated at the restricted HF determinant. Energies in units of the mean hopping; error reported relative to |E_HF-E_exact|."""
import numpy as np, sys
from pyscf import fci
sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_dimerF_hubbard import F
from b_shared import sq
lu=np.linspace(np.log(1e-4),np.log(1e3),48); H=lu[1]-lu[0]; UF=np.r_[0,np.exp(lu)]; WF=np.r_[1e-4*H/np.expm1(H),np.exp(lu)*H]/np.pi
Feven=lambda s:F(abs(s)); Fodd=lambda s:np.sign(s)*F(abs(s))
def weight(C,fr,m):
    W=0
    for f in fr:
        s,u=np.linalg.eigh(C[f].T@C[f]); s=np.clip(s,0,1); W=W+(u*(1-abs(1-2*s)**(2*m))/2)@u.T
    return W
def make(rng,kind):
    ns={'dimer':2,'polar':2,'polarUU':2,'hund':2,'chain4':4,'net4':4,'net6':6,'hund3':3}[kind]; no=2 if kind.startswith('hund') else 1; n=ns*no; site=np.repeat(np.arange(ns),no); h=np.zeros((n,n))
    t=lambda:-rng.uniform(.4,1.6)
    for a in range(ns):
        for b in range(a):
            if a-b==1 or kind.startswith('net') and rng.random()<.5:
                if no==1: h[a,b]=t()
                else: h[2*a,2*b]=t(); h[2*a+1,2*b+1]=t()*.6; h[2*a,2*b+1]=.2*t()*rng.choice([-1,1])
    h=h+h.T
    d=rng.uniform(0,1.5 if kind in('chain4','net4','net6','hund','hund3') else 6 if kind.startswith('polar') else 0); e=rng.uniform(-d,d,ns); 
    if kind.startswith('polar'): e=np.array([d/2,-d/2])
    U=rng.uniform(.5,10)*np.ones(ns); 
    if kind not in('dimer','polar'): U=U*rng.uniform(.6,1.4,ns)
    J=.0 if no==1 else rng.uniform(.05,.25); g=np.zeros((n,)*4); h=h+np.diag(e[site])
    for s in range(ns):
        o=np.where(site==s)[0]
        for p in o:
            g[p,p,p,p]=U[s]
            for q in o:
                if p!=q: g[p,p,q,q]=(1-2*J)*U[s]; g[p,q,p,q]=g[p,q,q,p]=J*U[s]
        for s2 in range(ns):
            if s2!=s:
                for p in o:
                    for q in np.where(site==s2)[0]: g[p,p,q,q]=0
    nel=2 if ns==2 and no==1 else 2*rng.integers(1,n) if kind.startswith('net') else n
    return h,g,site,int(nel),dict(U=U.mean(),d=d,J=J)
def rhf(h,g,no,rng):
    """restricted Hartree-Fock by regularised Newton steps, four starts, lowest minimum; None if none converges"""
    n=len(h); best=None; A=2*g.reshape(n*n,-1)-g.transpose(0,2,1,3).reshape(n*n,-1); fock=lambda P:h+(A@P.ravel()).reshape(n,n); en=lambda C:(lambda P:np.sum(P*(h+fock(P))))(C[:,:no]@C[:,:no].T); m=no*(n-no)
    for tr in range(4):
        e,C=np.linalg.eigh(h+(0 if tr==0 else np.diag(rng.uniform(-.5,.5,n)*g.max()))); E=en(C)
        for it in range(200):
            O,V=C[:,:no],C[:,no:]; f=fock(O@O.T); G=4*(O.T@f@V).ravel()
            if abs(G).max()<1e-9: break
            ov=np.einsum('pqrs,pi,qa,rj,sb->iajb',g,O,V,O,V,optimize=True); oo=np.einsum('pqrs,pi,qj,ra,sb->iajb',g,O,O,V,V,optimize=True)
            H=4*(np.kron(np.eye(no),V.T@f@V)-np.kron(O.T@f@O,np.eye(n-no)))+4*(4*ov-ov.transpose(0,3,2,1)-oo).reshape(m,m); w,U=np.linalg.eigh((H+H.T)/2); lam=0 if w[0]>1e-3 else .05-w[0]
            while True:
                x=-(U/(w+lam))@(U.T@G); x*=min(1,.5/abs(x).max()); X=np.zeros((n,n)); X[no:,:no]=x.reshape(no,-1).T; X-=X.T; Q=np.linalg.solve(np.eye(n)-X/2,np.eye(n)+X/2); C2=C@Q; E2=en(C2)
                if E2<=E+1e-10 or lam>1e6: break
                lam=max(4*lam,.1)
            C,E=C2,E2
        else: continue
        if best is None or E<best[0]-1e-9: P=C[:,:no]@C[:,:no].T; best=(E,C,P)
    return best
def parts(h,g,site,no,rng):
    E,C,P=rhf(h,g,no,rng); n=len(h); v=2*np.einsum('pqrs,rs->pq',g,P)
    # local potential: diagonal in the site orbitals (exact exchange potential of a density functional on the lattice)
    x=np.einsum('prqs,rs->pq',g,P); f=h+v-np.diag(np.diag(x)); O,V=C[:,:no],C[:,no:]; eo,u=np.linalg.eigh(O.T@f@O); O=O@u; ev,u=np.linalg.eigh(V.T@f@V); V=V@u
    K=np.einsum('pqrs,pi,qb,rj,sa->iajb',g,O,V,O,V,optimize=True).reshape(no*(n-no),-1); D=(ev[None]-eo[:,None]).ravel(); return E,O,V,D,(K+K.T)/2
def static(D,K,W2,f):
    A=W2@K@W2; d=np.maximum(D,2e-3); t=0
    for u,w in zip(UF,WF): q=np.sqrt(2*d/(d*d+u*u)); t+=w*f(np.linalg.eigvalsh(q[:,None]*A*q)).sum()
    return t
def exact(h,g,nel):
    """lowest singlet, dense diagonalisation"""
    n=len(h); s=fci.direct_spin1.FCI(); s.pspace_size=2000; s.nroots=12; s.davidson_only=False; e,c=s.kernel(h,g,n,(nel//2,nel//2)); e,c=np.atleast_1d(e),(c if isinstance(c,(list,tuple)) else [c])
    return min(x for x,y in zip(e,c) if fci.spin_op.spin_square(np.asarray(y).reshape(fci.cistring.num_strings(n,nel//2),-1),n,(nel//2,nel//2))[0]<.1)
if __name__=='__main__':
    kinds=sys.argv[1].split(','); N=int(sys.argv[2])
    for kind in kinds:
        rng=np.random.default_rng(7); R=[]; M=[]
        for t in range(N):
            h,g,site,nel,inf=make(rng,kind)
            if rhf(h,g,nel//2,np.random.default_rng(1)) is None: continue
            X=exact(h,g,nel); E,O,V,D,K=parts(h,g,site,nel//2,rng); fr=[np.where(site==s)[0] for s in range(site.max()+1)]; o=[E-X]
            for m in(1,2,4,None):
                W=np.eye(len(D)) if m is None else np.kron(sq(weight(O,fr,m)),sq(weight(V,fr,m)))
                for f in(Fodd,Feven): o.append(E+static(D,K,W,f)-X)
            R.append(o); M.append((inf['U'],inf['d'],inf['J'],nel,D.min()))
        R=np.array(R); N=len(R); np.savez(f'/tmp/w/r3m_{kind}.npz',R=R,M=np.array(M)); tot=R[:,0].mean(); lab=['HF']+[f'm{m} {s}' for m in(1,2,4,'inf') for s in('odd','even')]
        print(f'{kind:8s} n={N} mean HF error {tot:.3f} | '+' '.join(f'{l}: {abs(R[:,i]).mean()/tot*100:.0f}% (bias {R[:,i].mean()/tot*100:+.0f})' for i,l in enumerate(lab) if i),flush=True)
