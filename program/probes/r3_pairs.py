"""Stage 1 probe 2: many pairs.  E_c = int n(r)/2 e_c(sbar(r)) N(r) dr with N(r)= number of opposite-spin partners in the hole, N = int n_s(r') h(r,r') dr' / int h(r,r')^2 dr' (one for a single pair). Valence+core, HF orbitals. Exact total correlation energies from the literature (Chakravorty/Davidson atoms; O'Neill-Gill style values for molecules, from memory: check before use)."""
import numpy as np; from pyscf import gto,scf,dft
T=np.loadtxt('/tmp/w/harmonium.txt'); ec=lambda s:np.interp(np.log(s),np.log(T[:,0]),T[:,1])
S={'He':('He',42.0),'Be':('Be',94.3),'Ne':('Ne',390.5),'Mg':('Mg',438.3),'Ar':('Ar',722.2),'H2':('H 0 0 0;H 0 0 .7414',40.8),'LiH':('Li 0 0 0;H 0 0 1.595',83.0),'CH4':('C 0 0 0; H .6276 .6276 .6276; H -.6276 -.6276 .6276; H -.6276 .6276 -.6276; H .6276 -.6276 -.6276',299.),'H2O':('O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',371.),'N2':('N 0 0 0;N 0 0 1.0977',549.),'F2':('F 0 0 0;F 0 0 1.412',757.),'CO':('C 0 0 0;O 0 0 1.128',535.),'HF':('F 0 0 0;H 0 0 .917',389.)}
for k,(at,ex) in S.items():
    mol=gto.M(atom=at,basis='def2-tzvp',verbose=0); m=scf.RHF(mol).run(); g=dft.gen_grid.Grids(mol); g.atom_grid=(35,86); g.build(); r,w=g.coords,g.weights; f=mol.eval_gto('GTOval_sph',r)@m.mo_coeff[:,m.mo_occ>0]; n=(f*f).sum(1); q=n>1e-7; r,w,f,n=r[q],w[q],f[q],n[q]
    M=np.zeros(len(n)); A=np.zeros(len(n)); B=np.zeros(len(n)); H2=np.zeros(len(n))
    c0=np.zeros(len(n))
    for i in range(0,len(n),1500):
        J=slice(i,i+1500); G=(f[J]@f.T)**2/n[J][:,None]*w; R=((r[J][:,None]-r[None])**2).sum(2) if len(n)<3 else (r[J]**2).sum(1)[:,None]+(r**2).sum(1)[None]-2*r[J]@r.T
        c0[J]=(G*R).sum(1); A[J]=(G*n).sum(1); B[J]=(((f[J]@f.T)**2/n[J][:,None])**2*w).sum(1)
    for i in range(0,len(n),1500):
        J=slice(i,i+1500); G=(f[J]@f.T)**2/n[J][:,None]*w; M[J]=.5*(G*c0).sum(1)/3
    N=A/B; e1=-1e3*(w*n*ec(np.clip(M,1e-3,60))).sum(); e2=-1e3*(w*n*ec(np.clip(M,1e-3,60))*N).sum(); print(f'{k:4s} exact {ex:6.1f} | one partner {e1:6.1f} ratio {ex/e1:.2f} | N partners {e2:6.1f} error {100*(e2/ex-1):+.0f}% | mean N {(w*n*N).sum()/(w*n).sum():.2f} charge {2*(w*n).sum():.3f}',flush=True)
