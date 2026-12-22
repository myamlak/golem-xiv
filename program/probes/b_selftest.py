from b_pairs import *
from pyscf import fci
# H4: two pairs, HF: pair-product operator vs exact H projected on the same 36-dim space (all within 4e4o CASCI)
mol=gto.M(atom='H 0 0 0; H 0 0 1.2; H 1.5 0 0; H 1.5 0 1.2',basis='sto-3g',verbose=0); S=mol.intor('int1e_ovlp'); w,U=np.linalg.eigh(S); L=U/np.sqrt(w)@U.T
q=.5**.5; Ca=np.stack([(L[:,0]+L[:,1])*q,(L[:,0]-L[:,1])*q,(L[:,2]+L[:,3])*q,(L[:,2]-L[:,3])*q],1)
E=Efun(mol,'hf+0*pbe,',np.zeros((4,0)),Ca); e,r,_=solve(E,2)
h=Ca.T@scf.hf.get_hcore(mol)@Ca; g=ao2mo.restore(1,ao2mo.kernel(mol,Ca),4); H=fci.direct_spin1.pspace(h,g,4,(2,2),np=10000)
ad=H[0]; st=fci.cistring.make_strings(range(4),2); n=len(st); A,B=divmod(np.arange(36) if not isinstance(ad,tuple) else 0,n) if not isinstance(ad,tuple) else ad
pn=lambda x,i:bin((int(x)>>(2*i))&3).count('1'); k=[t for t in range(36) if all(pn(st[A[t]],i)+pn(st[B[t]],i)==2 for i in(0,1))]
ex=np.linalg.eigvalsh(H[1][np.ix_(k,k)])+mol.energy_nuc(); print('rms',r,'\npair op ',np.round(e[:12],5),'\nexact MS=0',np.round(ex[:12],5))
