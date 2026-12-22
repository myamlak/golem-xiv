"""b_shared with (a) gaps from a one-shot local KS potential on the HF density, D = F_vv x 1 - 1 x F_oo ; (b) three treatments of negative response channels: even, zero, odd."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_shared import share,sq,F,xx,wx
from pyscf import gto,scf,dft,ao2mo,mcscf,lo
def core(D,K):
    w,U=np.linalg.eigh((D+D.T)/2); mn=w[0]; w=np.maximum(w,1e-6); Kt=U.T@K@U; sc=np.median(w); t=np.zeros(3)
    for u,q in zip(sc*xx/(1-xx),wx/2*sc/(1-xx)**2):
        g=np.sqrt(2*w/(w*w+u*u)); s=np.linalg.eigvalsh(g[:,None]*Kt*g[None]); p=F(abs(s)); pos=p[s>0].sum(); neg=p[s<=0].sum(); t+=2*q/(2*np.pi)*np.array([pos+neg,pos,pos-neg])
    return t,mn
def go(name,geo,basis,nc,Rs,xc='pbe,'):
    dm=None; print(f'--- {name} {basis} gaps {xc}: R | FCI | errors kcal/mol: RHF | even zero odd (W) | even (no W) | UHF | min gap, trWo',flush=True)
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0); m=scf.RHF(mol); m.conv_tol=1e-10; m.max_cycle=300; m.kernel(dm); dm=m.make_rdm1()
        k=dft.RKS(mol); k.xc=xc; k.grids.level=2; Fk=k.get_fock(dm=dm); no=mol.nelectron//2-nc; n=mol.nao-nc; C=m.mo_coeff; 
        CO=C[:,:no+nc]; CV=C[:,no+nc:]; e,u=np.linalg.eigh(CO.T@Fk@CO); CO=(CO@u)[:,nc:]; eo=e[nc:]; ev,u=np.linalg.eigh(CV.T@Fk@CV); CV=CV@u; C2=np.hstack([CO,CV])
        O=slice(0,no);V=slice(no,n); g=ao2mo.restore(1,ao2mo.kernel(mol,C2),n); K=np.einsum('ibja->iajb',g[O,V,O,V]).reshape(no*(n-no),-1); D=np.diag((ev[None]-eo[:,None]).ravel())
        S=mol.intor('int1e_ovlp')
        if basis in('sto-3g','minao'): L=sq(S)@C2; fr=[list(range(a,b)) for _,_,a,b in mol.aoslice_by_atom()]
        else: iao=lo.vec_lowdin(lo.iao.iao(mol,C[:,:no+nc]),S); L=iao.T@S@C2; pm=lo.iao.reference_mol(mol); fr=[list(range(a,b)) for _,_,a,b in pm.aoslice_by_atom()]
        Wo,Wv=share(L[:,O],fr),share(L[:,V],fr); W=np.kron(sq(Wo),sq(Wv)); t,mn=core(D,W@K@W); t0,_=core(D,K)
        mc=mcscf.CASCI(m,n,no*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]
        c=m.mo_coeff.copy();qq=c.copy(); kk=no+nc; c[:,kk-1]=.8*qq[:,kk-1]+.6*qq[:,kk]; d=qq.copy(); d[:,kk-1]=.8*qq[:,kk-1]-.6*qq[:,kk]
        uu=scf.UHF(mol); uu.max_cycle=300; Eu=min(uu.kernel(np.array([c[:,:kk]@c[:,:kk].T,d[:,:kk]@d[:,:kk].T])),m.e_tot); H=m.e_tot
        print(f'{R:5.2f} {X:11.5f} | {(H-X)*627.5:7.1f} | '+' '.join(f'{(H+v-X)*627.5:7.1f}' for v in t)+f' | {(H+t0[0]-X)*627.5:7.1f} | {(Eu-X)*627.5:7.1f} | {mn:.3f} {np.trace(Wo):.2f}',flush=True)
if __name__=='__main__':
    ch=lambda n:(lambda R:'; '.join(f'H 0 0 {i*R}' for i in range(n)))
    di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
    wat=lambda R:f'O 0 0 0; H {R*np.sin(.912)} 0 {R*np.cos(.912)}; H {-R*np.sin(.912)} 0 {R*np.cos(.912)}'
    J={'a':[('H2',ch(2),'cc-pvdz',0,[.74,1.2,1.6,2,3,5]),('H4 chain',ch(4),'sto-3g',0,[.8,1.2,1.6,2,3,5]),('H8 chain',ch(8),'sto-3g',0,[.8,1.2,1.6,2,3])],
       'b':[('N2',di('N','N'),'sto-3g',2,[1.1,1.4,1.7,2,2.5,3.5,5])], 'e':[('F2',di('F','F'),'sto-3g',2,[1.3,1.42,1.7,2,3,5])],
       'c':[('H2O sym',wat,'sto-3g',1,[.96,1.4,1.8,2.4,3.5]),('C2',di('C','C'),'sto-3g',2,[1.24,1.6,2,2.8])],
       'd':[('HF',di('F','H'),'sto-3g',1,[.92,1.4,2,3,5]),('LiH',di('Li','H'),'6-31g',0,[1.6,2.4,3.2,5]),('CO',di('C','O'),'sto-3g',2,[1.13,1.5,2,3])]}
    for a in J[sys.argv[1]]: go(*a)
