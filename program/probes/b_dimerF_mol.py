"""Dimer-referenced spin-response functional on molecules with HF orbitals vs FCI (frozen core) in the same basis."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_dimerF_hubbard import F
from pyscf import gto,scf,fci,ao2mo,mcscf,cc
x,wx=np.polynomial.legendre.leggauss(40); xx=(1+x)/2
def Ec(e,C,eri_mo,no,nc):
    # active occ nc..no ; eri_mo[p,q,r,s] full MO tensor of the active block (index from nc)
    o=no-nc; n=eri_mo.shape[0]; O=slice(0,o); V=slice(o,n); ea=e[nc:]
    J=eri_mo[O,O,V,V].transpose(0,2,1,3).reshape(o*(n-o),-1); K=np.einsum('ibja->iajb',eri_mo[O,V,O,V]).reshape(o*(n-o),-1)
    D=np.diag((ea[V][None]-ea[O][:,None]).ravel())-J+K; w,U=np.linalg.eigh((D+D.T)/2); Kt=U.T@K@U; mind=w[0]; w=np.maximum(w,1e-4)
    sc=np.median(w); t=0
    for u,q in zip(sc*xx/(1-xx),wx/2*sc/(1-xx)**2):
        g=np.sqrt(2*w/(w*w+u*u)); s=np.linalg.eigvalsh(g[:,None]*Kt*g[None]); t+=2*q/(2*np.pi)*F(abs(s)).sum()
    return t,mind
def run(name,geo,basis,nc,Rs,charge=0):
    dm=None; rows=[]
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0,charge=charge); m=scf.RHF(mol); m.conv_tol=1e-10; m.max_cycle=200; m.kernel(dm); dm=m.make_rdm1()
        no=mol.nelectron//2; n=mol.nao; C=m.mo_coeff; eri=ao2mo.restore(1,ao2mo.kernel(mol,C[:,nc:]),n-nc)
        t,mind=Ec(m.mo_energy,C,eri,no,nc)
        mc=mcscf.CASCI(m,n-nc,(no-nc)*2); mc.fcisolver.conv_tol=1e-9; mc.fix_spin_(ss=0); X=mc.kernel()[0]
        u=scf.UHF(mol); a,b=(m.make_rdm1()/2,)*2; g=u.get_init_guess(key='minao'); g=np.array(g); 
        # break symmetry by HOMO-LUMO mixing
        c=C.copy(); th=.6; c[:,no-1]=np.cos(th)*C[:,no-1]+np.sin(th)*C[:,no]; d=C.copy(); d[:,no-1]=np.cos(th)*C[:,no-1]-np.sin(th)*C[:,no]
        u.max_cycle=300; Eu=min(u.kernel(np.array([c[:,:no]@c[:,:no].T,d[:,:no]@d[:,:no].T])),m.e_tot)
        rows.append((R,X,m.e_tot,m.e_tot+t,Eu,mind))
    print(f'--- {name} {basis}: R | FCI | errors in kcal/mol: RHF, RHF+F, UHF | min eig D')
    for r in rows: print(f'{r[0]:5.2f} {r[1]:11.5f} | {(r[2]-r[1])*627.5:8.1f} {(r[3]-r[1])*627.5:8.1f} {(r[4]-r[1])*627.5:8.1f} | {r[5]:.3f}',flush=True)
if __name__=='__main__':
    ch=lambda n:(lambda R:'; '.join(f'H 0 0 {i*R}' for i in range(n)))
    di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
    sq=lambda R:f'H 0 0 0; H {R} 0 0; H 0 {R} 0; H {R} {R} 0'
    wat=lambda R:f'O 0 0 0; H {R*np.sin(.912)} 0 {R*np.cos(.912)}; H {-R*np.sin(.912)} 0 {R*np.cos(.912)}'
    J={'a':[('H2',ch(2),'sto-3g',0,[.74,1.2,1.6,2,3,5]),('H2',ch(2),'cc-pvdz',0,[.74,1.2,1.6,2,3,5]),('H4 chain',ch(4),'sto-3g',0,[.8,1.2,1.6,2,3,5]),('H8 chain',ch(8),'sto-3g',0,[.8,1.2,1.6,2,3]),('H4 square',sq,'sto-3g',0,[.9,1.3,1.8,2.5])],
       'b':[('N2',di('N','N'),'sto-3g',2,[1.1,1.4,1.7,2,2.5,3.5]),('F2',di('F','F'),'sto-3g',2,[1.3,1.42,1.7,2,3])],
       'c':[('H2O sym',wat,'sto-3g',1,[.96,1.4,1.8,2.4,3.5]),('C2',di('C','C'),'sto-3g',2,[1.24,1.6,2,2.8]),('HF',di('F','H'),'sto-3g',1,[.92,1.4,2,3]),('LiH',di('Li','H'),'6-31g',0,[1.6,2.4,3.2,5])],
       'd':[('H4 chain',ch(4),'6-31g',0,[.8,1.2,1.6,2,3]),('N2',di('N','N'),'6-31g',2,[1.1])] }
    for a in J[sys.argv[1]]: run(*a)
