"""Which sharing weight? s = eigenvalue of the atom-restricted overlap. min: 2min(s,1-s) per two-centre bond; fluct: 4s(1-s) (number fluctuation of an atomic hybrid); root: sqrt of it."""
import b_shared, b_lib, b2_lib, sys, numpy as np
from b2_lib import *; from b_bond import atom,B
def mk(kind):
    def share(C,frags):
        W=0
        for idx in frags:
            s,u=np.linalg.eigh(C[idx].T@C[idx]); s=np.clip(s,0,1); w={'min':np.minimum(s,1-s),'fluct':2*s*(1-s),'root':2*s*(1-s)}[kind]; W=W+(u*w)@u.T
        if kind=='root': W=sq(W)
        return W
    return share
kinds=('min','fluct','root')
def allk(mol,m,C,nc):
    o=[]
    for k in kinds: b2_lib.share=mk(k); o.append(static2(mol,m,C,nc))
    return o
di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
def curve(name,geo,bas,nc,Rs):
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=bas,verbose=0); m=scf.RHF(mol); m.max_cycle=200; m.kernel(); no=mol.nelectron//2; mc=mcscf.CASCI(m,mol.nao-nc,(no-nc)*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]
        print(f'{name:4s} {R:4.2f} RHF {(m.e_tot-X)*627.5:6.1f} | '+' '.join(f'{k} {(m.e_tot+r[0]-X)*627.5:7.1f}' for k,r in zip(kinds,allk(mol,m,m.mo_coeff,nc))),flush=True)
def hub():
    from b_dimerF_hubbard import rhf,chain; from pyscf import fci
    for lab,n,no,d in(('8-ch N=8',8,4,0),('8-ch N=6',8,3,0),('6-ch N=4',6,2,0),('asym d=2',2,1,2),('asym d=5',2,1,5),('ionic6 d=3',6,3,3)):
        for U in(2,4,8):
            h=chain(n,0); h=h+np.diag([d/2*(-1)**i for i in range(n)]); eri=np.zeros((n,)*4); eri[range(n),range(n),range(n),range(n)]=U; X=fci.direct_spin1.kernel(h,eri,n,(no,no),max_cycle=300)[0]; E,e,C,p=rhf(h,U,no); V=np.einsum('xi,xa->xia',C[:,:no],C[:,no:]).reshape(n,-1); D=np.diag((e[no:][None]-e[:no][:,None]).ravel()); o=[E+core(D,U*V.T@V)[0]]
            for k in kinds: s=mk(k); fr=[[i] for i in range(n)]; W=np.kron(sq(s(C[:,:no],fr)),sq(s(C[:,no:],fr))); o.append(E+core(D,W@(U*V.T@V)@W)[0])
            print(f'{lab:10s} U {U} err/site RHF {(E-X)/n:+.4f} | none {(o[0]-X)/n:+.4f} '+' '.join(f'{k} {(v-X)/n:+.4f}' for k,v in zip(kinds,o[1:])),flush=True)
def bond(names):
    for s in names:
        geo,nc,ref=B[s]; bas='cc-pvtz'; mol=gto.M(atom=geo,basis=bas,verbose=0); m=scf.RHF(mol).run(); a=sum(atom(mol.atom_symbol(i),bas) for i in range(mol.natm)); o=[]
        for t,mn,P,CO,CV,dm in allk(mol,m,m.mo_coeff,nc): E,E0,I=dyn(mol,P,CO,CV,dm,level=2); o.append(((a[0]+a[2]-m.e_tot-t-E[1])*627.5,-t*627.5))
        print(f'{s:5s} ref {ref:6.1f} HF {(a[0]-m.e_tot)*627.5:6.1f} HF+PBEc {(a[0]+a[2]-m.e_tot-E0[1])*627.5:6.1f} | on-top PBEc: '+' '.join(f'{k} {v[0]:6.1f} (st {v[1]:5.1f})' for k,v in zip(kinds,o)),flush=True)
J={'N2':(di('N','N'),'sto-3g',2,[1.1,1.4,1.7,2.,2.5,3.5]),'CO':(di('C','O'),'sto-3g',2,[1.13,1.5]),'HF':(di('F','H'),'sto-3g',1,[.92,1.4,2.]),'LiH':(di('Li','H'),'6-31g',1,[1.6,2.4]),'F2':(di('F','F'),'sto-3g',2,[1.3,1.42,1.7,2.]),'H2O':(lambda r:f'O 0 0 0; H {.7572/.9584*r} 0 {.5865/.9584*r}; H {-.7572/.9584*r} 0 {.5865/.9584*r}','sto-3g',1,[.96,1.4,1.8,2.4]),'H8':(lambda R:';'.join(f'H 0 0 {i*R}' for i in range(8)),'sto-3g',0,[.8,1.2,1.6,2.])}
if __name__=='__main__':
    a=sys.argv[1]; hub() if a=='hub' else bond(sys.argv[2].split(',')) if a=='bond' else [curve(k,*J[k]) for k in a.split(',')]
