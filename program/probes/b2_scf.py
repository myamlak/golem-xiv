"""Self-consistent orbitals: direct minimisation of E_HF+E_static over all occupied-virtual rotations (numerical gradient). kcal/mol errors vs FCI."""
from b2_lib import *; from scipy.optimize import minimize; from scipy.linalg import expm
di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
def orth(X,S): e,u=np.linalg.eigh(X.T@S@X); return X@(u/np.sqrt(e))@u.T
def run(name,geo,basis,nc,Rs):
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0); m=scf.RHF(mol); m.max_cycle=200; m.kernel(); S=mol.intor('int1e_ovlp'); no=mol.nelectron//2; n=mol.nao
        mc=mcscf.CASCI(m,n-nc,(no-nc)*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]; g=dft.gen_grid.Grids(mol); g.level=1; g.build()
        def en(C): dm=2*C[:,:no]@C[:,:no].T; return m.energy_tot(dm=dm)+static(mol,m,C,nc,grid=g)[0]
        def rot(x): x=x.reshape(no,-1); return expm(np.block([[np.zeros((no,no)),-x],[x.T,np.zeros((n-no,n-no))]]))
        def opt(C,steps=4):
            E=en(C)
            for it in range(steps):
                r=minimize(lambda x:en(C@rot(x)),np.zeros(no*(n-no)),method='BFGS',options=dict(maxiter=25,gtol=2e-4,eps=1e-4)); C=orth(C@rot(r.x),S); d=E-r.fun; E=min(E,r.fun)
                if d<1e-5: break
            return E,C
        out=[]; st={'rhf':m.mo_coeff}
        u=scf.UHF(mol); u.max_cycle=300; u.level_shift=.1; d=np.array(u.get_init_guess(key='atom')); a,b=mol.aoslice_by_atom()[0][2:]; q=np.full(n,.5); q[a:b]=1.5; d=np.array([d[0]*np.sqrt(np.outer(q,q)),d[1]*np.sqrt(np.outer(2-q,2-q))]); u.kernel(d); dt=u.make_rdm1().sum(0); s=sq(S); w,v=np.linalg.eigh(s@dt@s); st['uno']=np.linalg.solve(s,v)[:,::-1]
        for k,C in st.items(): e0=en(C); e1,C1=opt(C); W=static(mol,m,C1,nc,grid=g); out.append(f'{k}: {(e0-X)*627.5:7.1f} -> {(e1-X)*627.5:7.1f} (trW {np.trace(W[2]):.2f} gap {W[1]:.3f})')
        print(f'{name:4s} {R:4.2f} RHF {(m.e_tot-X)*627.5:7.1f} UHF {(u.e_tot-X)*627.5:7.1f} | '+' | '.join(out),flush=True)
J={'CO':(di('C','O'),'sto-3g',2),'HF':(di('F','H'),'sto-3g',1),'LiH':(di('Li','H'),'6-31g',1),'N2':(di('N','N'),'sto-3g',2),'F2':(di('F','F'),'sto-3g',2)}
if __name__=='__main__': run(sys.argv[1],*J[sys.argv[1]],[float(x) for x in sys.argv[2].split(',')])
