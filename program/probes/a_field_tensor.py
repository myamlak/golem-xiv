"""TENSOR version: W(r)=(n/2)c(r)^-1, chi=n(W^2+u^2)^-1.  Coupled fluctuation field: chi(r,iu)=n/(w(r)^2+u^2), w=3n/(2c); induced potential solves div[(1+4 pi chi) grad phi]=4 pi div(chi E0)
in a Gaussian basis (weak form), instead of the local wp^2/3 depolarisation. No parameters. Also same with the VV10 gap."""
import sys,numpy as np,scipy.linalg as sl
from pyscf import gto,dft
src=open('/mnt/project-files/dft-tddft/probes/a_lt_aniso.py').read(); ns={'np':np,'__name__':'x'}; ns['sys']=type('S',(),{'argv':['','He']}); exec(src[src.index('M={'):src.index('\nx,wx=')],ns); M=ns['M']
x,wx=np.polynomial.legendre.leggauss(10); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in sys.argv[1].split(','):
    big=s.startswith(('poly','H2x','Hmet')) or s=='C6H6'; mol=gto.M(atom=M[s][0],basis='aug-cc-pvdz' if big else 'aug-cc-pvtz',verbose=0); m=dft.RKS(mol); m=m.density_fit(); m.xc='pbe'; m.grids.level=1 if big else 2; m.kernel()
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=n>1e-8; r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]; del ao
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_rr').reshape(9,mol.nao,-1),C,C)
    D=np.array([((f@d[a])*f).sum(1) for a in range(3)]); c=np.zeros((len(n),3,3))
    for a in range(3):
        for b in range(3): c[:,a,b]=(n/2)*r[:,a]*r[:,b]-r[:,a]*D[b]-r[:,b]*D[a]+((f@q[3*a+b])*f).sum(1)
    ev,V=np.linalg.eigh(c); ev=np.maximum(ev,1e-12); gt=(n[:,None]/2/ev)**2
    ex=lambda z,l:[.04*2.6**k for k in range({0:(6 if z<3 else 9),1:(5 if z<3 else 8),2:(3 if z<3 else 5)}[l])] if len(M[s][0].split(';'))>1 else [.01*2.2**k for k in range(14)]
    am=gto.M(atom=M[s][0],basis={a:[[l,[e,1.]] for l in(0,1,2) for e in ex(gto.charge(a),l)] for a in set(mol.elements)},verbose=0)
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-7]/np.sqrt(e[e>1e-7]); dP=np.array([a@U for a in dft.numint.eval_ao(am,r,deriv=1)[1:]]); T=U.T@T@U
    al=[]
    for u in np.r_[0,uu]:
        X=np.einsum('g,ga,gxa,gya->xyg',w*n,1/(gt+u*u),V,V,optimize=True); S=T/(4*np.pi); v=np.zeros((3,S.shape[0]))
        for a in range(3):
            Y=sum(X[a,b][:,None]*dP[b] for b in range(3)); S=S+dP[a].T@Y; v[a]=Y.sum(0)
        S=(S+S.T)/2; al.append(X.sum(2)-v@sl.solve(S,v.T,assume_a='sym'))
    al=np.array(al); iso=np.trace(al,axis1=1,axis2=2)/3; C6=3/np.pi*(wu*iso[1:]**2).sum(); rf=M[s][1]
    e6=''.join(' %.3f'%(3/np.pi*(wu*np.linalg.eigvalsh(al[1:])[:,k]**2).sum()/mol.nelectron**2) for k in(0,2))
    print(f'{s:6s} ref {rf:7.1f} | tensor-field C6 {C6:9.2f} ({100*(C6/rf-1) if rf else 0:+.0f}%) /N^2 {C6/mol.nelectron**2:.3f} (perp,par{e6}) a0 {iso[0]:.2f} {np.linalg.eigvalsh(al[0]).round(1)}',flush=True)
