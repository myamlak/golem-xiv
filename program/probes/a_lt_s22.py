"""S22 dimers: rPW86+PBEc (VV10's semilocal partner), CP-corrected, plus VV10-form nonlocal energy with
 (a) VV10 gap C=.0093,b=5.9 ; (b) scalar localisation gap 3n/(2 tr c). Saves arrays-free table of E_nl for a list of b."""
import sys,numpy as np,json
from pyscf import gto,dft
from ase.data.s22 import create_s22_system
name,basis=sys.argv[1],sys.argv[2]; H=627.5095
at=create_s22_system(name); pos=at.positions; Z=at.get_chemical_symbols()
# split fragments by connectivity
R=np.linalg.norm(pos[:,None]-pos[None],axis=2); rad=np.array([.4 if z=='H' else .8 for z in Z]); con=R<rad[:,None]+rad[None]+.05
A={0}
while True:
    B={j for i in A for j in np.where(con[i])[0]}|A
    if B==A: break
    A=B
B=set(range(len(Z)))-A; assert B
BL=[4.,5.9,8.,11.]
import ctypes as ct; LIB=ct.CDLL('/tmp/w/nlk.so')
def run(real):
    mol=gto.M(atom=[[Z[i] if i in real else 'X-'+Z[i],pos[i]] for i in range(len(Z))],basis=basis,verbose=0)
    m=dft.RKS(mol).density_fit(); m.xc='rpw86,pbe'; m.grids.level=2; m.conv_tol=1e-8; e=m.kernel(); assert m.converged
    # NL grid
    g=dft.gen_grid.Grids(mol); g.atom_grid=(50,194); g.prune=dft.gen_grid.sg1_prune; g.build(); r,w=g.coords,g.weights
    C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; gr=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1)
    K=n>1e-7; r,w,f,gr,n=r[K],w[K],f[K],gr[:,K],n[K]
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('pq,pi,qj->ij',mol.intor('int1e_r2'),C,C)
    c=(n/2)*(r*r).sum(1)-2*sum(r[:,a]*((f@d[a])*f).sum(1) for a in range(3))+((f@q)*f).sum(1); c=np.maximum(c,1e-12)
    wp2=4*np.pi*n; kF=(3*np.pi**2*n)**(1/3)
    out={}
    for k,wg2 in(('VV',.0093*((gr**2).sum(0)/n**2)**2),('LT',(1.5*n/c)**2)):
        w0=np.sqrt(wg2+wp2/3); bl=[5.9] if k=='VV' else BL; E=np.zeros(len(bl)); kap=kF**2/np.sqrt(wp2)
        P=lambda v:np.ascontiguousarray(v,dtype=float).ctypes.data_as(ct.c_void_p)
        X=[np.array(v,dtype=float,order='C') for v in (r[:,0],r[:,1],r[:,2],w0,kap,w*n,bl)]
        LIB.nl(len(n),*[P(v) for v in X[:6]],len(bl),P(X[6]),E.ctypes.data_as(ct.c_void_p)); out[k]=E
    return e,out
D,a,b=run(A|B),run(A),run(B)
e0=(D[0]-a[0]-b[0])*H; vv=(D[1]['VV']-a[1]['VV']-b[1]['VV'])*H; lt=(D[1]['LT']-a[1]['LT']-b[1]['LT'])*H
ref=at.info.get('ref') 
from ase.data.s22 import data
dat=data.get(name) or {}; rf=dat.get('interaction energy CC'); rf=rf*23.0605 if rf else None
print(json.dumps(dict(name=name,ref=rf,semi=e0,vv10=e0+vv[0],b=BL,lt=[e0+x for x in lt])),flush=True)
