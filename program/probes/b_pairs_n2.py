from b_pairs import *
xc=sys.argv[1]; bas='cc-pvdz' if len(sys.argv)<3 else sys.argv[2]
# selftest: HF energies must be reproduced exactly inside the pair-product space
at=gto.M(atom='N 0 0 0',basis=bas,spin=3,verbose=0); a=dft.UKS(at); a.xc=xc; a.grids.level=2; a.kernel()
for R in [1.1,1.4,1.8,2.4,4.0]:
    mol=gto.M(atom=f'N 0 0 0; N 0 0 {R}',basis=bas,verbose=0); n=at.nao; da,db=a.make_rdm1(); g=np.zeros((2,2*n,2*n)); g[0,:n,:n]=da;g[0,n:,n:]=db;g[1,:n,:n]=db;g[1,n:,n:]=da
    m,occ,C=uno(mol,xc,g); r=dft.RKS(mol); r.xc=xc; r.grids.level=2; r.kernel(); 
    if occ[7]<.02: C=r.mo_coeff; order=[4,5,6,7,8,9]; # placeholder, pairs chosen by exchange below
    core=C[:,:4]; O=C[:,4:7]; V=C[:,7:10] if occ[7]>=.02 else C[:,7:12]
    # pair each occupied with the virtual of largest dipole-type coupling |<o|z|v>| or exchange integral
    er=lambda o,v:mol.intor('int2e',aosym='s1').reshape((mol.nao,)*4) if False else 0
    K=np.zeros((3,V.shape[1])); 
    vk=scf.hf.get_jk(mol,[np.outer(O[:,i],O[:,i]) for i in range(3)])[1]
    for i in range(3): K[i]=np.einsum('pi,pq,qi->i',V,vk[i],V)
    from scipy.optimize import linear_sum_assignment
    _,j=linear_sum_assignment(-K); Ca=np.stack([x for i in range(3) for x in (O[:,i],V[:,j[i]])],1)
    E=Efun(mol,xc,core,Ca); o=[solve(E,3,beta=b) for b in(0,10,20)]
    s=f'{xc} R={R} RKS {r.e_tot:.4f} BS-UKS {m.e_tot:.4f} 2N {2*a.e_tot:.4f} | '+' | '.join(f'b{b}: {e[0]:.4f} (rms {rm*Ha:.2f}, minE {mi:.4f})' for b,(e,rm,mi) in zip((0,10,20),o))
    if 'hf' in xc: 
        hf=scf.RHF(mol).run(); mc=mcscf.CASSCF(hf,6,6); mc.fix_spin_(ss=0); mc.kernel(); s+=f' || CASSCF {mc.e_tot:.4f} NEVPT2 {mc.e_tot+mrpt.NEVPT(mc).kernel():.4f}'
    print(s,flush=True)
