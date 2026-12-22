"""+ EXCHANGE-HOLE KERNEL f=-|gamma|^2/(2 n n' r12) (parameter free; -1/2 Hartree for one orbital). HOLE-AVERAGED c (c_ab/n averaged over the exchange hole once; total conserved). TENSOR version: W(r)=(n/2)c(r)^-1, chi=n(W^2+u^2)^-1.  Coupled fluctuation field: chi(r,iu)=n/(w(r)^2+u^2), w=3n/(2c); induced potential solves div[(1+4 pi chi) grad phi]=4 pi div(chi E0)
in a Gaussian basis (weak form), instead of the local wp^2/3 depolarisation. No parameters. Also same with the VV10 gap."""
import sys,numpy as np,scipy.linalg as sl
from pyscf import gto,dft
src=open('/mnt/project-files/dft-tddft/probes/a_lt_aniso.py').read(); ns={'np':np,'__name__':'x'}; ns['sys']=type('S',(),{'argv':['','He']}); exec(src[src.index('M={'):src.index('\nx,wx=')],ns); M=ns['M']
x,wx=np.polynomial.legendre.leggauss(10); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in sys.argv[1].split(','):
    big=s.startswith(('poly','H2x','Hmet')) or s=='C6H6'; mol=gto.M(atom=M[s][0],basis='aug-cc-pvdz' if big else 'aug-cc-pvtz',verbose=0); m=dft.RKS(mol); m=m.density_fit(); m.xc='pbe'; m.grids.level=1 if big else 2; m.kernel(); nat=mol.natm; G2=dft.gen_grid.Grids(mol); G2.atom_grid=((60,302) if nat==1 else (40,194) if nat<=4 else (30,110) if nat<=8 else (25,86)); G2.prune=None; G2.build(); m.grids=G2
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=(n>1e-7)&(w>1e-10); r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]; del ao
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
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-5]/np.sqrt(e[e>1e-5]); dP=np.array([a@U for a in dft.numint.eval_ao(am,r,deriv=1)[1:]]); T=U.T@T@U; A2=dft.numint.eval_ao(am,r,deriv=2); gP=-(A2[4]+A2[7]+A2[9])@U/(4*np.pi); del A2
    Kc=T/(4*np.pi); wg=w[:,None]*gP; F=np.zeros_like(Kc); h=f/n[:,None]
    B=1200
    for i in range(0,len(n),B):
        R12=np.sqrt(np.maximum((r[i:i+B]**2).sum(1)[:,None]+(r**2).sum(1)[None]-2*r[i:i+B]@r.T,0)); I=np.arange(i,min(i+B,len(n)))
        k=1/np.maximum(R12,1e-6); k[I-i,I]=2.38/w[I]**(1/3)   # mean 1/r over a cell of volume w
        rs=.45*np.minimum(w[I][:,None],w[None])**(1/3); k=np.where(R12<rs,np.minimum(k,2.38/np.minimum(w[I][:,None],w[None])**(1/3)),k)
        k*=-2*(f[I]@h.T)*(h[I]@f.T)      # |gamma|^2/(2nn') = (2 sum ff')^2/(2nn')
        F+=wg[I].T@(k@wg)
    F=(F+F.T)/2; KF=np.linalg.solve(Kc,F); lam=np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Kc),np.linalg.solve(np.linalg.cholesky(Kc),F).T))
    o=[]; N2=mol.nelectron**2
    for lab in('H','pgg','half'):
        L=np.eye(len(Kc))+(0 if lab=='H' else KF if lab=='pgg' else -.5*np.eye(len(Kc))); al=[]
        for u in np.r_[0,uu]:
            X=np.einsum('g,ga,gxa,gya->xyg',w*n,1/(gt+u*u),V,V,optimize=True); S=np.zeros_like(Kc); v=np.zeros((3,len(Kc)))
            for a in range(3):
                Y=sum(X[a,b][:,None]*dP[b] for b in range(3)); S=S+dP[a].T@Y; v[a]=Y.sum(0)
            al.append(X.sum(2)-v@L@np.linalg.solve(Kc+S@L,v.T))
        al=np.array(al); iso=np.trace(al,axis1=1,axis2=2)/3; C6=3/np.pi*(wu*iso[1:]**2).sum(); rf=M[s][1]
        o.append(f'{lab}: C6 {C6:.2f} ({100*(C6/rf-1) if rf else 0:+.0f}%) /N^2 {C6/N2:.3f} a0 {iso[0]:.2f} {np.linalg.eigvalsh((al[0]+al[0].T)/2).round(1)}')
    print(f'{s:6s} ref {M[s][1]:7.1f} | '+' | '.join(o)+f' | ng {len(n)} naux {len(Kc)} kernel eig {lam[0]:.2f}..{lam[-1]:.2f}',flush=True)
