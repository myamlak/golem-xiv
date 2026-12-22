"""HOLE-AVERAGED c (c_ab/n averaged over the exchange hole once; total conserved). TENSOR version: W(r)=(n/2)c(r)^-1, chi=n(W^2+u^2)^-1.  Coupled fluctuation field: chi(r,iu)=n/(w(r)^2+u^2), w=3n/(2c); induced potential solves div[(1+4 pi chi) grad phi]=4 pi div(chi E0)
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
    ip=lambda F: (f*(w*F)[:,None]).T@f
    c0=c.copy(); one=ip(np.ones(len(n)))
    for a in range(3):
        for b in range(3): c[:,a,b]=2*((f@ip(c0[:,a,b]/n))*f).sum(1)
    chk=(abs(np.einsum('g,gab->ab',w,c-c0)).max(), abs(one-np.eye(len(one))).max())
    ev,V=np.linalg.eigh(c); ev=np.maximum(ev,1e-12); gt=(n[:,None]/2/ev)**2; gs=(1.5*n/ev.sum(1))**2; wp=4*np.pi*n/3
    ex=lambda z,l:[.04*2.6**k for k in range({0:(6 if z<3 else 9),1:(5 if z<3 else 8),2:(3 if z<3 else 5)}[l])] if len(M[s][0].split(';'))>1 else [.01*2.2**k for k in range(14)]
    am=gto.M(atom=M[s][0],basis={a:[[l,[e,1.]] for l in(0,1,2) for e in ex(gto.charge(a),l)] for a in set(mol.elements)},verbose=0)
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-7]/np.sqrt(e[e>1e-7]); dP=np.array([a@U for a in dft.numint.eval_ao(am,r,deriv=1)[1:]]); T=U.T@T@U
    R={}
    for tag in('T','S'):
        al=[];lo=[]
        for u in np.r_[0,uu]:
            G=gt if tag=='T' else np.repeat(gs[:,None],3,1)
            X=np.einsum('g,ga,gxa,gya->xyg',w*n,1/(G+u*u),V,V,optimize=True); S=T/(4*np.pi); v=np.zeros((3,S.shape[0]))
            for a in range(3):
                Y=sum(X[a,b][:,None]*dP[b] for b in range(3)); S=S+dP[a].T@Y; v[a]=Y.sum(0)
            S=(S+S.T)/2; al.append(X.sum(2)-v@sl.solve(S,v.T,assume_a='sym')); lo.append((w*n/(G+wp[:,None]+u*u).T).sum()/3)
        al=np.array(al); iso=np.trace(al,axis1=1,axis2=2)/3; N2=mol.nelectron**2; c6=lambda q:3/np.pi*(wu*q[1:]**2).sum(); E=np.linalg.eigvalsh(al)
        R[tag]=f'C6f {c6(iso):9.2f} C6loc {c6(np.array(lo)):9.2f} /N^2 {c6(iso)/N2:.3f} (perp {c6(E[:,0])/N2:.3f} par {c6(E[:,2])/N2:.3f}) a0 {iso[0]:.2f} {E[0].round(1)}'
    print(f'{s:6s} ref {M[s][1]:7.1f} | TENS {R["T"]} | SCAL {R["S"]} | chk {chk[0]:.1e} {chk[1]:.1e}',flush=True)
