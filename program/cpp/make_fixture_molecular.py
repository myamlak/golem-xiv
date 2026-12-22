"""Reference values of the molecular tests: water, cc-pVDZ, Hartree-Fock orbitals, geometry of the qcx fixture times 1 and 1.8. Printed for B; grid and values written for A."""
import sys,os; P='/mnt/project-files/dft-tddft/probes/'; sys.path.insert(0,P); import numpy as np, b2_lib; from b2_lib import *; from b3_weights import mk; from b4_rsh import G; from pyscf import lib
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'correlation/tests/data')
share=mk('fluct'); lu=np.linspace(np.log(1e-4),np.log(1e3),34); h=lu[1]-lu[0]; U=np.r_[0,np.exp(lu)]; W=np.r_[1e-4*h/np.expm1(h),np.exp(lu)*h]/np.pi
from scipy.special import hyp0f1
def exact(s):   # F, F' by the closed integral
    s=np.abs(s); y=np.arange(0,28,.12); w=np.full(len(y),.12); w[0]=.06; c=.5/np.cosh(y)**2; x=s[:,None]*c; r=np.sqrt(1+x*x); return -4*(w*(x*x/r-.5*x*x/(r+1))).sum(1)
for sc in(1.,1.8):
    d,hh=1.430428808*sc,1.107157044*sc; mol=gto.M(atom=[['O',(0,0,0)],['H',(d,hh,0)],['H',(-d,hh,0)]],unit='B',basis='cc-pvdz',verbose=0); m=scf.RHF(mol); m.conv_tol=1e-13; m.kernel(); no=5; C=m.mo_coeff; dm=m.make_rdm1(); Fk=m.get_fock(dm=dm)
    S=mol.intor('int1e_ovlp'); X=lo.vec_lowdin(lo.iao.iao(mol,C[:,:no],minao='sto-3g'),S); T=X.T@S; pm=lo.iao.reference_mol(mol,'sto-3g'); fr=[list(range(a,b)) for _,_,a,b in pm.aoslice_by_atom()]
    CO,CV=C[:,:no],C[:,no:]; eo,u=np.linalg.eigh(CO.T@Fk@CO); CO=CO@u; ev,u=np.linalg.eigh(CV.T@Fk@CV); CV=CV@u; Wo,Wv=share(T@CO,fr),share(T@CV,fr); nv=CV.shape[1]
    K=np.einsum('ibja->iajb',ao2mo.kernel(mol,(CO,CV,CO,CV),compact=False).reshape(no,nv,no,nv)).reshape(no*nv,-1); R=np.kron(sq(Wo),sq(Wv)); Kt=R@K@R; D=np.maximum((ev[None]-eo[:,None]).ravel(),2e-3); E=0; Q=0
    for q,wt in zip(U,W):
        g=np.sqrt(2*D/(D*D+q*q)); s,V=np.linalg.eigh(g[:,None]*Kt*g[None]); E+=wt*(np.sign(s)*exact(s)).sum(); V=g[:,None]*V; Q=Q+wt*(V*G(s))@V.T
    pt=np.array([[.6,.5,.1],[0,.4,.3]])*sc; ao=mol.eval_gto('GTOval_sph',pt); f=np.einsum('gi,ga->gia',ao@CO,ao@CV).reshape(2,-1)@R
    print(f'scale {sc} E_HF {m.e_tot:.10f} E_static {E:.10f} gap {ev[0]-eo[-1]:.8f} dPi',np.einsum('gp,gp->g',f@Q,f),'n',np.einsum('gp,pq,gq->g',ao,dm,ao),flush=True)
src=open(P+'a_field_smear.py').read().split("if __name__=='__main__':")[0].replace('.density_fit()','')
GR={}; src=src.replace("    r,w=m.grids.coords,m.grids.weights;","    r,w=m.grids.coords,m.grids.weights; GR['g']=np.c_[r,w];").replace('conv_tol=1e-9','conv_tol=1e-13'); os.environ.update(XC='hf',GR='20,50'); exec(src)
if True:
    d,hh=1.430428808*lib.param.BOHR,1.107157044*lib.param.BOHR
    for mu in(0,.5):
        exec(src.replace("dP=smooth(am,r,SM*s2)@U",f"dP=smooth(am,r,SM*s2+{0 if mu==0 else 1/(4*mu*mu)})@U")); e=energy([('O',(0,0,0),0),('H',(d,hh,0),0),('H',(-d,hh,0),0)],'cc-pvdz'); print(f'A mu {mu}: E_field {e[2]:.10f} C6 {e[5]:.8f} points {e[3]} naux {e[4]}')
    GR['g'].astype('<f8').tofile(out+'/water_grid.bin'); print(GR['g'].shape)
