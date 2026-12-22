"""Coupled fluctuation field: chi(r,iu)=n/(w(r)^2+u^2), w=3n/(2c); induced potential solves div[(1+4 pi chi) grad phi]=4 pi div(chi E0)
in a Gaussian basis (weak form), instead of the local wp^2/3 depolarisation. No parameters. Also same with the VV10 gap."""
import sys,numpy as np,scipy.linalg as sl
from pyscf import gto,dft
src=open('/mnt/project-files/dft-tddft/probes/a_lt_aniso.py').read(); ns={'np':np,'__name__':'x'}; ns['sys']=type('S',(),{'argv':['','He']}); exec(src[src.index('M={'):src.index('\nx,wx=')],ns); M=ns['M']
x,wx=np.polynomial.legendre.leggauss(10); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in sys.argv[1].split(','):
    big=s.startswith(('poly','H2x','Hmet')) or s=='C6H6'; mol=gto.M(atom=M[s][0],basis='aug-cc-pvdz' if big else 'aug-cc-pvtz',verbose=0); m=dft.RKS(mol); m=m.density_fit(); m.xc='pbe'; m.grids.level=1 if big else 2; m.kernel()
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=n>1e-8; r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]; del ao
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('pq,pi,qj->ij',mol.intor('int1e_r2'),C,C)
    c=(n/2)*(r*r).sum(1)-2*sum(r[:,a]*((f@d[a])*f).sum(1) for a in range(3))+((f@q)*f).sum(1); c=np.maximum(c,1e-12)
    ex=lambda z,l:[.04*2.6**k for k in range({0:(6 if z<3 else 9),1:(5 if z<3 else 8),2:(3 if z<3 else 5)}[l])] if len(M[s][0].split(';'))>1 else [.01*2.2**k for k in range(14)]
    am=gto.M(atom=M[s][0],basis={a:[[l,[e,1.]] for l in(0,1,2) for e in ex(gto.charge(a),l)] for a in set(mol.elements)},verbose=0)
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-7]/np.sqrt(e[e>1e-7]); dP=np.array([a@U for a in dft.numint.eval_ao(am,r,deriv=1)[1:]]); T=U.T@T@U
    out=[]
    for wg2 in((1.5*n/c)**2,.0093*((g**2).sum(0)/n**2)**2):
        al=[]
        for u in np.r_[0,uu]:
            chi=w*n/(wg2+u*u+1e-12); S=T/(4*np.pi)
            for a in range(3): S=S+dP[a].T@(chi[:,None]*dP[a])
            v=np.array([dP[a].T@chi for a in range(3)]); al.append(np.eye(3)*chi.sum()-v@sl.solve(S,v.T,assume_a='pos'))
        iso=np.trace(np.array(al),axis1=1,axis2=2)/3; out.append((3/np.pi*(wu*iso[1:]**2).sum(),iso[0],np.linalg.eigvalsh(al[0]).round(1)))
    N2=mol.nelectron**2; rf=M[s][1]
    print(f'{s:6s} ref {rf:7.1f} | LT-field C6 {out[0][0]:9.2f} /N^2 {out[0][0]/N2:.3f} a0 {out[0][1]:.2f} {out[0][2]} | VV-gap field C6 {out[1][0]:9.2f} /N^2 {out[1][0]/N2:.3f} a0 {out[1][1]:.2f}',flush=True)
