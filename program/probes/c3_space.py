"""C: active orbitals without user choice. Correlated pairs from B's functional: the electrons each orbital loses or gains, dE_static/d eps (Hellmann-Feynman), PBE orbitals and gaps."""
import sys,numpy as np; import b2_lib; from b2_lib import *; from b3_weights import mk
share=mk('fluct'); LU=np.linspace(np.log(1e-3),np.log(1e2),24); H=LU[1]-LU[0]; UF=np.r_[0,np.exp(LU)]; WF=np.r_[1e-3*H/np.expm1(H),np.exp(LU)*H]/np.pi
def Ered(eo,ev,Qo,Qv,K):
    E=0
    for u,w in zip(UF,WF):
        R=0
        for k,e in enumerate(eo): d=np.maximum(ev-e,2e-3); g=2*d/(d*d+u*u); R=R+np.kron(np.outer(Qo[k],Qo[k]),(Qv.T*g)@Qv)
        h=b2_lib.sq(R); s=np.linalg.eigvalsh(h@K@h); E+=w*(np.sign(s)*F(abs(s))).sum()
    return E
def shifts(at,bas='6-31g*'):
    mol=gto.M(atom=at,basis=bas,verbose=0); m=dft.RKS(mol,xc='pbe').density_fit(); m.grids.level=1; m.kernel(); no=mol.nelectron//2; C=m.mo_coeff; e=m.mo_energy; S=mol.intor('int1e_ovlp'); T=lo.vec_lowdin(lo.iao.iao(mol,C[:,:no]),S).T@S; fr=[list(range(a,b)) for _,_,a,b in lo.iao.reference_mol(mol).aoslice_by_atom()]
    CO,CV=C[:,:no],C[:,no:]; Q=[]; X=[]
    for c in(CO,CV):
        w,u=np.linalg.eigh(share(T@c,fr)); k=w>1e-3; Q.append(u[:,k]); X.append(c@(u[:,k]*np.sqrt(w[k])))
    a,b=X[0].shape[1],X[1].shape[1]; from pyscf import df; L=df.incore.cholesky_eri(mol,auxbasis='def2-universal-jkfit'); from pyscf import lib; L=lib.unpack_tril(L); B=np.einsum('Pmn,mi,na->Pia',L,X[0],X[1],optimize=True); K=np.einsum('Pib,Pja->iajb',B,B,optimize=True).reshape(a*b,-1); K=(K+K.T)/2
    eo,ev=e[:no],e[no:]; h=1e-3; E0=Ered(eo,ev,Q[0],Q[1],K); lab=mol.ao_labels(fmt=None); out=[]
    for i in list(range(max(0,no-10),no))+list(range(no,no+12)):
        x=e.copy(); x[i]+=h; d=(Ered(x[:no],x[no:],Q[0],Q[1],K)-E0)/h; out.append((i-no+1 if i<no else i-no+1,e[i]*27.2114,d))
    return E0,out,(a,b),C,mol,no
if __name__=='__main__':
    M={'ethylene':'C 0 0 .667; C 0 0 -.667; H 0 .923 1.238; H 0 -.923 1.238; H 0 .923 -1.238; H 0 -.923 -1.238','butadiene':'C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;H 0 0.106 -2.696; H 0 -1.7 -1.827','CH2O':'C 0 0 0; O 0 0 1.208; H 0 0.949 -0.587; H 0 -0.949 -0.587','glyoxal':'C 0 0.763 0; C 0 -0.763 0; O 0 1.388 1.0325; O 0 -1.388 -1.0325; H 0 1.234 -0.998; H 0 -1.234 0.998'}
    M['hexatriene']='; '.join(f'C 0 {y} {z}' for y,z in((-.36,-3.105),(.36,-1.963),(-.36,-.672*1),(.36,.672-.0),(-.36,1.963),(.36,3.105)))+'; H 0 .18 -4.04; H 0 -1.44 -3.11; H 0 1.44 -1.96; H 0 -1.44 -.67; H 0 1.44 .67; H 0 -1.44 1.96; H 0 1.44 3.11; H 0 -.18 4.04'
    for n in sys.argv[1].split(','):
        E,o,dim,C,mol,no=shifts(M[n]); pi=np.array([l[3]=='x' for l in mol.ao_labels(fmt=None)]); f=lambda k:'pi' if (C[pi][:,k]**2).sum()>.9*(C[:,k]**2).sum() else 's'
        print(n,'E_static %.4f'%E,'pairs',dim,' '.join(f"{k}:{f(k+no-1)}:{d:+.3f}" for k,e,d in o),flush=True)
