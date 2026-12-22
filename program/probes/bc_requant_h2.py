"""Requantised KS energy, two-level test on H2.
Classical phase space of UKS determinants in span{sigma_g, sigma_u}: S^2 x S^2 (one alpha, one beta electron).
Its geometric quantisation is spin-1/2 x spin-1/2 = the 4 M_S=0 states. The operator H with
<Phi|H|Phi> = E_KS[Phi] is H = sum c_mn s_m(alpha) s_n(beta), c = coefficients of the bilinear part of
E_KS(n_alpha, n_beta). For E = HF this is exact (gives CASCI(2,2)); the residual measures non-bilinearity."""
import sys, json, numpy as np
from pyscf import gto, scf, dft, fci
Ha=27.2114
def fit(mf, C2, dcore=None, n=8):
    th=2*np.pi*np.arange(n)/n; E=np.zeros((n,n))
    for a in range(n):
        for b in range(n):
            u=C2@np.array([np.cos(th[a]/2),np.sin(th[a]/2)]); v=C2@np.array([np.cos(th[b]/2),np.sin(th[b]/2)])
            d=np.array([np.outer(u,u),np.outer(v,v)])
            if dcore is not None: d=d+dcore/2
            E[a,b]=mf.energy_tot(dm=d)
    F=np.array([np.ones(n),np.sin(th),np.cos(th)])      # 1, x, z
    nrm=np.array([1,2,2.])/n
    c=np.einsum('mi,ij,nj->mn',F,E,F)*np.outer(nrm,nrm)
    res=E-np.einsum('mi,mn,nj->ij',F,c,F)
    return c,np.sqrt((res**2).mean()),E
def diag(c):
    s=[np.eye(2),np.array([[0,1],[1,0.]]),np.diag([1.,-1])]
    H=sum(c[m,n]*np.kron(s[m],s[n]) for m in range(3) for n in range(3))
    e,U=np.linalg.eigh(H)
    sw=np.zeros((4,4)); 
    for i in range(2):
        for j in range(2): sw[2*i+j,2*j+i]=1
    par=[U[:,k]@sw@U[:,k] for k in range(4)]     # +1 singlet, -1 triplet
    return [x for x,p in zip(e,par) if p>0],[x for x,p in zip(e,par) if p<0]
if __name__=='__main__':
    basis='aug-cc-pvtz' if len(sys.argv)<2 else sys.argv[1]
    out=[]
    for R in [0.74,1.0,1.5,2.0,2.5,3.0,4.0,6.0]:
        mol=gto.M(atom=f'H 0 0 0; H 0 0 {R}',basis=basis,verbose=0)
        hf=scf.RHF(mol).run(); cis=fci.FCI(hf); cis.nroots=8; ee,cv=cis.kernel()
        ss=[fci.spin_op.spin_square0(c,mol.nao,2)[0] for c in cv]
        S=[e for e,s in zip(ee,ss) if s<.5]; T=[e for e,s in zip(ee,ss) if s>.5]
        rec={'R':R,'FCI':[S[0],T[0],S[1:4]]}
        print(f'R={R} FCI S0 {S[0]:.4f} T {T[0]:.4f} S* {[round(x,4) for x in S[1:4]]}')
        for xc in ['hf','lda,vwn','pbe','pbe0','r2scan','lc_blyp']:
            m=dft.RKS(mol); m.xc=xc; m.grids.level=2; m.kernel()
            u=dft.UKS(mol); u.xc=xc; u.grids=m.grids
            c,res,E=fit(u,m.mo_coeff[:,:2]); s,t=diag(c)
            rec[xc]={'RKS':m.e_tot,'S':s,'T':t,'res':res}
            print(f'   {xc:8s} RKS {m.e_tot:.4f}  S {[round(x,4) for x in s]} T {[round(x,4) for x in t]} rms nonbilinear {res*Ha:.3f} eV')
        out.append(rec)
    json.dump(out,open('/mnt/project-files/dft-tddft/probes/bc_requant_h2.json','w'),indent=1,default=float)
