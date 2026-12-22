"""Pair lattice (one or more active pairs), exact exchange + DFT correlation, against CASSCF/NEVPT2."""
from b_pairs import *
what=sys.argv[1]; xc=sys.argv[2]; bas='cc-pvdz'
def geo(x):
    if what=='FH': return f'F 0 0 0; H 0 0 {x}'
    if what=='F2': return f'F 0 0 0; F 0 0 {x}'
    a=np.deg2rad(x); y,z=.9289,1.2321; return f'C 0 0 .6695; C 0 0 -.6695; H 0 {y} {z}; H 0 {-y} {z}; H {y*np.sin(a)} {y*np.cos(a)} {-z}; H {-y*np.sin(a)} {-y*np.cos(a)} {-z}'
X={'FH':[.92,1.4,2.,3.],'F2':[1.41,1.8,2.4,4.],'C2H4':[0,45,70,90]}[what]; rows=[]; mo=None
for x in X:
    mol=gto.M(atom=geo(x),basis=bas,verbose=0); r=scf.RHF(mol); 
    g=scf.UHF(mol).get_init_guess(); r.kernel(); no=mol.nelectron//2; C=r.mo_coeff
    # broken-symmetry start: mix HOMO and LUMO
    ks=dft.UKS(mol); ks.xc=xc; ks.kernel(); C=ks.mo_coeff[0]; q=np.pi/5; Oa=C[:,:no].copy(); Ob=C[:,:no].copy(); Oa[:,-1]=np.cos(q)*C[:,no-1]+np.sin(q)*C[:,no]; Ob[:,-1]=np.cos(q)*C[:,no-1]-np.sin(q)*C[:,no]
    m,occ,U=uno(mol,xc,np.array([Oa@Oa.T,Ob@Ob.T])); 
    if occ[no]<.01: U=C
    EF=Efun(mol,xc,U[:,:no-1],U[:,no-1:no+1]); o=[solve(EF,1,ns=300,beta=b) for b in(0,5,10,20)]
    rows.append((x,ks.e_tot,m.e_tot,*[q[0][0] for q in o],*[(q[0][1]-q[0][0])*Ha for q in o],o[2][1]*Ha,occ[no]))
R=rows[0]; print(what,xc,'rel. first point (eV): x RKS BS | lattice beta 0 5 10 20 | S-T same | rms(b10) uno',*[f'\n  {a[0]}: '+' '.join(f'{(a[k]-R[k])*Ha:.2f}' for k in(1,2))+' | '+' '.join(f'{(a[k]-R[k])*Ha:.2f}' for k in(3,4,5,6))+' | '+' '.join(f'{v:.2f}' for v in a[7:11])+f' | {a[11]:.2f} {a[12]:.2f}' for a in rows],flush=True)
