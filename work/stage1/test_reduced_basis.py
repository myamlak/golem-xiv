import numpy as np, time
from pyscf import gto, scf, cc
SHELLS=[(-2,6),(-2,5),(-2,4),(-1,4),(-1,3),(-1,2),(-1,1)]
def basis_reduced(wp,wz,L,nlow,nhigh):
    lo,hi=min(wp,wz)/2,max(wp,wz)/2; bas=[]
    for l,(a,b) in enumerate(SHELLS[:L+1]):
        b2=b+int(np.ceil(np.log(hi/lo)/np.log(1.9))) if hi>lo else b
        ks=list(range(a,b2))
        if nlow: ks=ks[nlow:]
        if nhigh: ks=ks[:-nhigh] if nhigh>0 else ks
        if not ks: continue
        bas+=[[l,[lo*1.9**k,1.]] for k in ks]
    return bas
def run(ne,wp,wz,L,trim):
    nl,nh=trim
    bas=basis_reduced(wp,wz,L,nl,nh)
    mol=gto.M(atom='ghost-He 0 0 0',basis={'ghost-He':bas},verbose=0); mol.nelectron=ne
    R=mol.intor('int1e_rr').reshape(3,3,mol.nao,mol.nao); h=mol.intor('int1e_kin')+.5*(wp**2*(R[0,0]+R[1,1])+wz**2*R[2,2])
    m=scf.RHF(mol); m.get_hcore=lambda *a:h; m.energy_nuc=lambda *a:0.; m.conv_tol=1e-10
    m.init_guess='1e'; m.kernel()
    if not m.converged: m=scf.addons.remove_linear_dep_(m,1e-8); m.kernel()
    c=cc.CCSD(m); c.conv_tol=1e-8; c.max_cycle=100; c.kernel(); et=c.ccsd_t() if ne>2 else 0.
    return mol.nao,m.e_tot,-1e3*(c.e_corr+et)
if __name__=='__main__':
    for ne,wp,wz,L,exact,tag in [(4,1.0,0.7,4,100.6261,'cigar1'),(8,10.,10.,4,316.3412,'iso8w10'),(4,0.3,0.21,4,84.3547,'cigar2')]:
        for trim in [(1,1),(2,1),(1,2),(2,2),(3,2)]:
            t=time.time(); nao,ehf,ec=run(ne,wp,wz,L,trim)
            print(tag,trim,'nao',nao,'Ehf',round(ehf,6),'Ec',round(ec,3),'err%',round(100*(ec/exact-1),2),'t',round(time.time()-t,1),flush=True)
