"""Sharing-weighted, dimer-referenced spin-response functional. Hubbard (any filling) and molecules vs FCI."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_dimerF_hubbard import F,rhf,chain
from pyscf import gto,scf,fci,ao2mo,mcscf,lo
x,wx=np.polynomial.legendre.leggauss(60); xx=(1+x)/2
def share(C,frags):
    W=0
    for idx in frags:
        s,u=np.linalg.eigh(C[idx].T@C[idx]); W=W+(u*np.clip(np.minimum(s,1-s),0,None))@u.T
    return W
def sq(M): e,u=np.linalg.eigh(M); return (u*np.sqrt(np.clip(e,0,None)))@u.T
def core(D,K):
    w,U=np.linalg.eigh((D+D.T)/2); mn=w[0]; w=np.maximum(w,1e-6); Kt=U.T@K@U; sc=np.median(w); t=0
    for u,q in zip(sc*xx/(1-xx),wx/2*sc/(1-xx)**2):
        g=np.sqrt(2*w/(w*w+u*u)); t+=2*q/(2*np.pi)*F(abs(np.linalg.eigvalsh(g[:,None]*Kt*g[None]))).sum()
    return t,mn
def hub(h,U,no):
    E,e,C,p=rhf(h,U,no); n=len(h); V=np.einsum('xi,xa->xia',C[:,:no],C[:,no:]).reshape(n,-1); fr=[[i] for i in range(n)]
    W=np.kron(sq(share(C[:,:no],fr)),sq(share(C[:,no:],fr))); return E,E+core(np.diag((e[no:][None]-e[:no][:,None]).ravel()),W@(U*V.T@V)@W)[0]
def mol_run(name,geo,basis,nc,Rs,charge=0):
    dm=None; print(f'--- {name} {basis}: R | FCI | errors kcal/mol: RHF, noW(diag gap), W(diag gap), W(full D), UHF | min gaps | tr Wo',flush=True)
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0,charge=charge); m=scf.RHF(mol); m.conv_tol=1e-10; m.max_cycle=200; m.kernel(dm); dm=m.make_rdm1()
        no=mol.nelectron//2-nc; n=mol.nao-nc; C=m.mo_coeff[:,nc:]; e=m.mo_energy[nc:]; O=slice(0,no);V=slice(no,n); g=ao2mo.restore(1,ao2mo.kernel(mol,C),n)
        J=g[O,O,V,V].transpose(0,2,1,3).reshape(no*(n-no),-1); K=np.einsum('ibja->iajb',g[O,V,O,V]).reshape(no*(n-no),-1); D=np.diag((e[V][None]-e[O][:,None]).ravel())-J+K; Dd=np.diag(np.diag(D))
        if basis=='sto-3g': L=sq(mol.intor('int1e_ovlp'))@C; fr=[list(range(a,b)) for _,_,a,b in mol.aoslice_by_atom()]
        else: 
            co=m.mo_coeff[:,:no+nc]; iao=lo.iao.iao(mol,co); S=mol.intor('int1e_ovlp'); iao=lo.vec_lowdin(iao,S); L=iao.T@S@C; pm=lo.iao.reference_mol(mol); fr=[list(range(a,b)) for _,_,a,b in pm.aoslice_by_atom()]
        Wo,Wv=share(L[:,O],fr),share(L[:,V],fr); W=np.kron(sq(Wo),sq(Wv)); KW=W@K@W
        t0,_=core(Dd,K); t1,mn1=core(Dd,KW); t2,mn2=core(D,KW)
        mc=mcscf.CASCI(m,n,no*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; mc.fcisolver.nroots=1; X=mc.kernel()[0]
        c=m.mo_coeff.copy();q=c.copy(); k=no+nc; c[:,k-1]=.8*q[:,k-1]+.6*q[:,k]; d=q.copy(); d[:,k-1]=.8*q[:,k-1]-.6*q[:,k]
        u=scf.UHF(mol); u.max_cycle=300; Eu=min(u.kernel(np.array([c[:,:k]@c[:,:k].T,d[:,:k]@d[:,:k].T])),m.e_tot); H=m.e_tot
        print(f'{R:5.2f} {X:11.5f} | '+' '.join(f'{(v-X)*627.5:8.1f}' for v in(H,H+t0,H+t1,H+t2,Eu))+f' | {mn1:.3f} {mn2:.3f} | {np.trace(Wo):.2f}',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='h':
        print('Hubbard err/site: RHF | shared'); 
        for lab,h,no in [('dimer',chain(2,0),1),('8-chain',chain(8,0),4),('6-ch N=4',chain(6,0),2),('6-ch N=8',chain(6,0),4),('8-ch N=6',chain(8,0),3),('8-ch N=4',chain(8,0),2)]:
            for U in(1,2,4,6,10,20):
                n=len(h); eri=np.zeros((n,)*4); eri[range(n),range(n),range(n),range(n)]=U; X=fci.direct_spin1.kernel(h,eri,n,(no,no),max_cycle=300)[0]; E,Et=hub(h,U,no); print(f'{lab:9s} U {U:3d} | {(E-X)/n:+8.4f} | {(Et-X)/n:+8.4f}',flush=True)
        sys.exit()
    ch=lambda n:(lambda R:'; '.join(f'H 0 0 {i*R}' for i in range(n)))
    di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
    wat=lambda R:f'O 0 0 0; H {R*np.sin(.912)} 0 {R*np.cos(.912)}; H {-R*np.sin(.912)} 0 {R*np.cos(.912)}'
    J={'a':[('H2',ch(2),'cc-pvdz',0,[.74,1.2,1.6,2,3,5]),('H4 chain',ch(4),'sto-3g',0,[.8,1.2,1.6,2,3,5]),('H8 chain',ch(8),'sto-3g',0,[.8,1.2,1.6,2,3])],
       'b':[('N2',di('N','N'),'sto-3g',2,[1.1,1.4,1.7,2,2.5,3.5,5])], 'e':[('F2',di('F','F'),'sto-3g',2,[1.3,1.42,1.7,2,3,5])],
       'c':[('H2O sym',wat,'sto-3g',1,[.96,1.4,1.8,2.4,3.5]),('C2',di('C','C'),'sto-3g',2,[1.24,1.6,2,2.8])],
       'd':[('HF',di('F','H'),'sto-3g',1,[.92,1.4,2,3,5]),('LiH',di('Li','H'),'6-31g',0,[1.6,2.4,3.2,5]),('CO',di('C','O'),'sto-3g',2,[1.13,1.5,2,3])]}
    for a in J[sys.argv[1]]: mol_run(*a)
