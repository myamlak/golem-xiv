"""Semiclassical (Weyl/Bohr-Sommerfeld) levels: closed-shell determinants in span{g,u} form a sphere = spin 1;
levels are the 1/6,1/2,5/6 quantiles of E_KS over the sphere. HF row can be compared with exact 3-singlet CI."""
import numpy as np; from pyscf import gto,scf,dft; from bc_requant_h2 import fit,diag
Ha=27.2114; x,w=np.polynomial.legendre.leggauss(16); ph=2*np.pi*(np.arange(16)+.5)/16
def quant(P,W,q): 
    i=np.argsort(P); c=(np.cumsum(W[i])-.5*W[i])/W.sum(); return np.interp(q,c,P[i])
for R in(.74,1.5,2.5):
    mol=gto.M(atom=f'H 0 0 0; H 0 0 {R}',basis='cc-pvtz',verbose=0)
    for xc in('hf','pbe','lc_blyp'):
        m=dft.RKS(mol); m.xc=xc; m.grids.level=1; m.kernel(); C=m.mo_coeff[:,:2]; u=dft.UKS(mol); u.xc=xc; u.grids=m.grids
        E=[];W=[]
        # expand E(theta,phi): smooth -> spherical harmonic fit then dense sampling
        for a,b in zip(x,w):
            for p in ph[:8]:
                v=np.array([np.sqrt((1+a)/2),np.exp(1j*p)*np.sqrt((1-a)/2)]); c=C@v; D=np.outer(c,c.conj()).real
                Dm=2*np.outer(c,c.conj()); 
                vj=m.get_jk(mol,Dm.real,1)[0]; rho=m._numint.eval_rho(mol,m._numint.eval_ao(mol,m.grids.coords,deriv=1),Dm.real,xctype='GGA') if xc!='hf' else None
                om,al,hy=m._numint.rsh_and_hybrid_coeff(xc) if xc!='hf' else (0,0,1)
                def K(om=None):
                    kr=scf.hf.get_jk(mol,Dm.real,hermi=1,omega=om)[1]; ki=scf.hf.get_jk(mol,Dm.imag,hermi=2,omega=om)[1]; return np.sum(kr*Dm.real)+np.sum(ki*Dm.imag)
                ex=hy*K()+((al-hy)*K(om) if abs(om)>1e-9 else 0)
                e=mol.energy_nuc()+np.sum(m.get_hcore()*Dm.real)+.5*np.sum(vj*Dm.real)-.25*ex
                if xc!='hf': e+=(m._numint.eval_xc_eff(xc,rho,deriv=0,xctype='GGA')[0]*rho[0]*m.grids.weights).sum()
                E.append(e);W.append(b)
        E=np.array(E);W=np.array(W)
        # smooth interpolation: polynomial in (nx,ny,nz) up to degree 6
        X=lambda a,p:np.array([(np.sqrt(1-a*a)*np.cos(p))**i*a**j for i in range(9) for j in range(9-i)]).T
        A=X(np.repeat(x,8),np.tile(ph[:8],16)); cf=np.linalg.lstsq(A,E,rcond=1e-12)[0]
        rng=np.random.default_rng(0); aa=rng.uniform(-1,1,400000); pp=rng.uniform(0,2*np.pi,400000); P=X(aa,pp)@cf
        q=np.quantile(P,[1/6,.5,5/6]); c,_,_=fit(u,C); s,_=diag(c)
        print(f'R={R} {xc:8s} semiclassical {np.round(q,4)} excit {np.round((q[1:]-q[0])*Ha,2)} | requantised {np.round(s,4)} excit {np.round((np.array(s)[1:]-s[0])*Ha,2)}',flush=True)
