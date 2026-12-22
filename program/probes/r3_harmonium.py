"""Stage 1 probe: correlation energy of two electrons in a harmonic well (exact), as a function of the one-electron variance s=<x^2> of the restricted HF orbital; full and long-range (erf) parts.
Then: a pair in a real system with hole variance sbar gets e_c(sbar).  First test: He, H-, Li+, Be2+, H2 (one pair each): exact e_c against the value read off at the same variance."""
import numpy as np
from scipy.linalg import eigh
# relative motion: H = -d2/dr2 (mass 1/2) + w^2 r^2/4 + v(r), s wave, radial grid;  centre of mass: 3w/2
def exact(w,mu=None):
    from scipy.special import erf
    L=9/np.sqrt(w)*1.4; n=3000; r=np.linspace(0,L,n+2)[1:-1]; h=r[1]-r[0]; v=(1/r if mu is None else erf(mu*r)/r)+w*w*r*r/4
    from scipy.linalg import eigh_tridiagonal
    return eigh_tridiagonal(2/h**2+v,-np.ones(n-1)/h**2,select='i',select_range=(0,0))[0][0]+1.5*w
def hf(w,mu=None):
    from pyscf import gto,scf
    mol=gto.M(atom='ghost-He 0 0 0',basis={'ghost-He':[[0,[w/2*2.2**k,1.]] for k in range(-3,6)]},verbose=0); mol.nelectron=2; mol.spin=0; m=scf.RHF(mol); T=mol.intor('int1e_kin'); R2=mol.intor('int1e_r2'); m.get_hcore=lambda *a:T+.5*w*w*R2; m.energy_nuc=lambda *a:0.
    if mu is not None: g=(lambda: mol.with_range_coulomb(mu)); 
    if mu is None: m.kernel(); return m.e_tot,np.einsum('ij,ji',R2,m.make_rdm1())/2/3
    with mol.with_range_coulomb(mu): m._eri=mol.intor('int2e',aosym='s8'); 
    m.kernel(); return m.e_tot,np.einsum('ij,ji',R2,m.make_rdm1())/2/3
if __name__=='__main__':
    W=np.geomspace(.02,60,22); T=[]
    for w in W: e,s=hf(w); T.append((s,exact(w)-e))
    T=np.array(T); o=np.argsort(T[:,0]); T=T[o]; np.savetxt('/tmp/w/harmonium.txt',T); print('variance s, e_c (mhartree):',' '.join(f'{a:.3f}:{1e3*b:.1f}' for a,b in T[::3]))
    ec=lambda s:np.interp(np.log(s),np.log(T[:,0]),T[:,1])
    from pyscf import gto,scf
    for lab,at,q,ex in(('H-','H',-1,-.527751),('He','He',0,-2.903724),('Li+','Li',1,-7.279913),('Be2+','Be',2,-13.655566),('Ne8+','Ne',8,-93.906807),('H2','H 0 0 0;H 0 0 .7414',0,-1.174476),('H2 1.2A','H 0 0 0;H 0 0 1.2',0,None)):
        mol=gto.M(atom=at,charge=q,basis='aug-cc-pvqz' if 'Be' not in at and 'Li' not in at else 'cc-pvqz',verbose=0); m=scf.RHF(mol).run(); C=m.mo_coeff[:,0]
        with mol.with_common_orig((0,0,0)): r=np.einsum('xij,i,j->x',mol.intor('int1e_r'),C,C); rr=np.einsum('xij,i,j->x',mol.intor('int1e_rr'),C,C).reshape(3,3)
        S=np.linalg.eigvalsh(rr-np.outer(r,r)); s1=S.mean(); s2=np.exp(np.log(S).mean())
        print(f'{lab:8s} variance {S.round(3)}: model {1e3*ec(s1):6.1f} (geometric mean {1e3*ec(s2):6.1f}) '+(f'exact {1e3*(ex-m.e_tot):6.1f} mhartree' if ex else ''))
