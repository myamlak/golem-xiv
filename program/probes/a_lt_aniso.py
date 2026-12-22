"""Rotation-invariant directional gap: W(r) = (n/2) c(r)^-1 with the full 3x3 tensor c; chi = n (W^2 + wp^2/3 + u^2)^-1.
Hard cases + the earlier set. Prints C6 (iso) for VV10, scalar LT, tensor LT and static polarizability tensors."""
import sys,numpy as np
from pyscf import gto,dft
sys.argv,ARG=[sys.argv[0],''],sys.argv[1]
M={'He':('He 0 0 0',1.461),'Be':('Be 0 0 0',214),'Ne':('Ne 0 0 0',6.38),'Mg':('Mg 0 0 0',627),'Ar':('Ar 0 0 0',64.3),'Kr':('Kr 0 0 0',129.6),'Ca':('Ca 0 0 0',2121),'Zn':('Zn 0 0 0',284)}
src=open('/mnt/project-files/dft-tddft/probes/a_loctensor_c6.py').read(); ns={'np':np}; exec(src[src.index('A=np.arange'):src.index('x,wx=')],ns); M={**ns['M'],**M}
def poly(k): # all-trans C2kH2k+2 planar
    p=[];x=0;
    for i in range(2*k):
        y=.33*(-1)**i; p.append(('C',x,y)); p.append(('H',x,y+1.09*(-1)**i)); x+=1.19 if i%2==0 else 1.26
    p.append(('H',-0.94,-.22)); p.append(('H',p[-3][1]+.94,.22)); return '; '.join(f'{s} {a} {b} 0' for s,a,b in p)
for k in(1,2,3,5,8): M[f'poly{k}']=(poly(k),0)
for k in(1,2,4,8,16): M[f'H2x{k}']=('; '.join(f'H 0 0 {2.05*i}; H 0 0 {2.05*i+.7414}' for i in range(k)),0)
for k in(4,8,16): M[f'Hmet{k}']=('; '.join(f'H 0 0 {.95*i}' for i in range(k)),0)
x,wx=np.polynomial.legendre.leggauss(12); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in ARG.split(','):
    at,ref=M[s]; big=s.startswith(('poly','H2x','Hmet')) or s=='C6H6'; mol=gto.M(atom=at,basis='aug-cc-pvdz' if big else 'aug-cc-pvtz',verbose=0); m=dft.RKS(mol).density_fit(); m.xc='pbe'; m.grids.level=1 if big else 2; m.kernel()
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=n>1e-7; r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_rr').reshape(9,mol.nao,-1),C,C)
    D=np.array([((f@d[a])*f).sum(1) for a in range(3)]); c=np.zeros((len(n),3,3))
    for a in range(3):
        for b in range(3): c[:,a,b]=(n/2)*r[:,a]*r[:,b]-r[:,a]*D[b]-r[:,b]*D[a]+((f@q[3*a+b])*f).sum(1)
    e,V=np.linalg.eigh(c); e=np.maximum(e,1e-12); ct=e.sum(1); wp=4*np.pi*n/3
    gv=.0093*((g**2).sum(0)/n**2)**2; gl=(1.5*n/ct)**2; gt=(n[:,None]/2/e)**2; av=[];al=[];at_=[]
    for u in np.r_[0,uu]:
        av.append((w*n/(gv+wp+u*u)).sum()); al.append((w*n/(gl+wp+u*u)).sum()); at_.append(np.einsum('g,ga,gxa,gya->xy',w*n,1/(gt+wp[:,None]+u*u),V,V))
    F=3/np.pi; c6=lambda v:F*(wu*np.array(v[1:])**2).sum(); tt=[np.trace(z)/3 for z in at_]; ne=2*C.shape[1]
    print(f'{s:6s} ref {ref:7.1f} | VV10 {c6(av):9.2f} LT {c6(al):9.2f} LTtens {c6(tt):9.2f} | a0: VV {av[0]:.2f} LT {al[0]:.2f} tens eig {np.round(np.linalg.eigvalsh(at_[0]),2)} | C6/N^2 {c6(av)/ne**2:.3f} {c6(al)/ne**2:.3f} {c6(tt)/ne**2:.3f}',flush=True)
