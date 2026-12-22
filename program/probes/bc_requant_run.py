import sys,json,time; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
import numpy as np
from bc_requant import *
geo={'ethylene':('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321','x',2,2),
'butadiene':('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;H 0 0.106 -2.696; H 0 -1.7 -1.827','x',4,4)}
basis=sys.argv[1]; res={}
for name,(at,ax,nel,k) in geo.items():
    mol=gto.M(atom=at,basis=basis,verbose=0)
    lab=mol.ao_labels(fmt=None); pi=np.array([l[3] in('x','xy','xz') or (l[3]=='xy') for l in lab])
    for xc in ['hf','pbe','b3lyp','pbe0','bhandhlyp','camb3lyp','wb97x','lc_blyp']:
        t=time.time(); m=(scf.RHF(mol) if xc=='hf' else dft.RKS(mol)); 
        if xc!='hf': m.xc=xc; m.grids.level=2
        m.kernel(); C=m.mo_coeff; S=m.get_ovlp()
        w=np.array([ (C[pi,i]**2).sum()/(C[:,i]**2).sum() for i in range(C.shape[1])]); idx=[i for i in range(len(w)) if w[i]>.99]
        no=mol.nelectron//2; act=[i for i in idx if i<no][-nel//2:]+[i for i in idx if i>=no][:k-nel//2]
        ec,h,g,r=requant(mol,xc,act,nel,C,nsamp=500 if k<5 else 900)
        sp=spectrum(ec,h,g,k,nel,12); e0=sp[0]['e']
        print(f"{name:9s} {xc:9s} E0-E_SCF {(e0-m.e_tot)*Ha:+.2f} fit rms {r*Ha:.3f} eV | "+' '.join(f"{'SxTxQ'[x['mult']-1]}{(x['e']-e0)*Ha:.2f}[{x['w'][1]:.2f},{x['w'][2]:.2f}]" for x in sp[1:9]),f'{time.time()-t:.0f}s',flush=True)
