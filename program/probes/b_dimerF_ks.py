"""KS version: orbitals and gaps from a local potential (PBE or LDA, or LB94-like), exact-exchange energy, D=KS gap, K=(ib|ja). vs FCI."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_dimerF_hubbard import F
from pyscf import gto,scf,dft,fci,ao2mo,mcscf
x,wx=np.polynomial.legendre.leggauss(60); xx=(1+x)/2
def Ec(e,eri,o,mask=None,lin=False):
    n=eri.shape[0]; O=slice(0,o); V=slice(o,n)
    K=np.einsum('ibja->iajb',eri[O,V,O,V]).reshape(o*(n-o),-1); w=np.maximum((e[V][None]-e[O][:,None]).ravel(),1e-5); sc=np.median(w); t=0
    for u,q in zip(sc*xx/(1-xx),wx/2*sc/(1-xx)**2):
        g=np.sqrt(2*w/(w*w+u*u)); s=np.linalg.eigvalsh(g[:,None]*K*g[None]); t+=2*q/(2*np.pi)*F(abs(s)).sum()
    return t
def point(mol,nc,xc,dm):
    k=dft.RKS(mol); k.xc=xc; k.grids.level=2; k.conv_tol=1e-9; k.max_cycle=300; k.level_shift=.1; k.kernel(dm); dm=k.make_rdm1(); k.level_shift=0; k.kernel(dm); dm=k.make_rdm1()
    no=mol.nelectron//2; n=mol.nao; C=k.mo_coeff; h=scf.RHF(mol); Ex=h.energy_tot(dm=dm); eri=ao2mo.restore(1,ao2mo.kernel(mol,C[:,nc:]),n-nc)
    return Ex,Ex+Ec(k.mo_energy[nc:],eri,no-nc),k,dm
def run(name,geo,basis,nc,Rs,xc='pbe'):
    dm=None; dh=None; print(f'--- {name} {basis} {xc}: R | FCI | errors kcal/mol: EXX, EXX+F, PBE, UHF | gap',flush=True)
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0); Ex,Et,k,dm=point(mol,nc,xc,dm); no=mol.nelectron//2
        m=scf.RHF(mol).run(); mc=mcscf.CASCI(m,mol.nao-nc,(no-nc)*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=200; X=mc.kernel()[0]
        g=k.mo_energy[no]-k.mo_energy[no-1]; print(f'{R:5.2f} {X:11.5f} | {(Ex-X)*627.5:8.1f} {(Et-X)*627.5:8.1f} {(k.e_tot-X)*627.5:8.1f} | {g:.4f} {"" if k.converged else "NC"}',flush=True)
if __name__=='__main__':
    ch=lambda n:(lambda R:'; '.join(f'H 0 0 {i*R}' for i in range(n)))
    di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
    sq=lambda R:f'H 0 0 0; H {R} 0 0; H 0 {R} 0; H {R} {R} 0'
    wat=lambda R:f'O 0 0 0; H {R*np.sin(.912)} 0 {R*np.cos(.912)}; H {-R*np.sin(.912)} 0 {R*np.cos(.912)}'
    J={'a':[('H2',ch(2),'cc-pvdz',0,[.74,1.2,1.6,2,3,5]),('H4 chain',ch(4),'sto-3g',0,[.8,1.2,1.6,2,3,5]),('H8 chain',ch(8),'sto-3g',0,[.8,1.2,1.6,2,3]),('H4 square',sq,'sto-3g',0,[.9,1.3,1.8,2.5])],
       'b':[('N2',di('N','N'),'sto-3g',2,[1.1,1.4,1.7,2,2.5,3.5]),('F2',di('F','F'),'sto-3g',2,[1.3,1.42,1.7,2,3])],
       'c':[('H2O sym',wat,'sto-3g',1,[.96,1.4,1.8,2.4,3.5]),('C2',di('C','C'),'sto-3g',2,[1.24,1.6,2,2.8]),('HF',di('F','H'),'sto-3g',1,[.92,1.4,2,3]),('LiH',di('Li','H'),'6-31g',0,[1.6,2.4,3.2,5])]}
    for a in J[sys.argv[1]]: run(*a)
