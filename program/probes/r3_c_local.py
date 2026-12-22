"""C: sampling of determinants that is additive for separate fragments by construction.
Rotation exp(kappa); kappa Gaussian with covariance = overlap of orbital currents  M_{pq,rs} = int (p grad q - q grad p).(r grad s - s grad r):
positive semidefinite, follows any rotation of the active orbitals, zero between separate fragments.  Compared with uniform (Haar) rotations."""
import sys,itertools,numpy as np; from pyscf import gto,scf,dft,lo,fci; from scipy.linalg import expm; from scipy.stats import qmc,norm
XC=sys.argv[1] if len(sys.argv)>1 else 'lc_blyp'; NS=int(sys.argv[2]) if len(sys.argv)>2 else 1024; SC=20.
def setup(at,na):
    mol=gto.M(atom=at,basis='6-31g',verbose=0); m=scf.RHF(mol).run(); C=lo.Boys(mol,m.mo_coeff[:,:na]).kernel(m.mo_coeff[:,:na]); k=dft.UKS(mol,xc=XC); k.grids.level=1; k.grids.build(); r,w=k.grids.coords,k.grids.weights; ao=mol.eval_gto('GTOval_sph_deriv1',r)@C
    pr=list(itertools.combinations(range(na),2)); J=np.array([[ao[0][:,p]*ao[c][:,q]-ao[0][:,q]*ao[c][:,p] for c in(1,2,3)] for p,q in pr]); M=np.einsum('acg,bcg,g->ab',J,J,w); x,u=np.linalg.eigh(M); return mol,C,k,pr,(u*np.sqrt(np.maximum(x,0)))@u.T
def rot(z,na,pr,S,mode):
    if mode=='haar': return np.linalg.qr(z.reshape(na,na))[0]
    k=np.zeros((na,na)); v=SC*S@z[:len(pr)]
    for (p,q),x in zip(pr,v): k[p,q]=x; k[q,p]=-x
    return expm(k)
def feats(Da,Db):
    n=len(Da); D=Da+Db; iu=np.triu_indices(n); f=lambda A:np.array([A[i,j]*(1 if i==j else 2) for i,j in zip(*iu)]); g=np.einsum('pq,rs->pqrs',D,D)/2-(np.einsum('ps,rq->pqrs',Da,Da)+np.einsum('ps,rq->pqrs',Db,Db))/2
    g=(g+g.transpose(1,0,2,3))/2; g=(g+g.transpose(0,1,3,2))/2; g=(g+g.transpose(2,3,0,1))/2; return np.r_[1,f(D),g.ravel()]
def run(at,na,ne,mode,occ,seed):
    mol,C,k,pr,S=setup(at,na); Z=norm.ppf(np.clip(qmc.Sobol(2*na*na,seed=seed).random(NS),1e-9,1-1e-9)); A=[];b=[]
    for z,(oa,ob) in zip(Z,itertools.cycle(occ)):
        D=[(lambda q:q@q.T)((rot(z[j*na*na:(j+1)*na*na],na,pr,S,mode))[:,list(o)]) for j,o in((0,oa),(1,ob))]; P=np.array([C@d@C.T for d in D]); h=k.get_hcore(); v=k.get_veff(mol,P); e=np.einsum('ij,sji->',h,P)+v.ecoul+v.exc+mol.energy_nuc(); A.append(feats(*D)); b.append(e)
    A,b=np.array(A),np.array(b); x=np.linalg.lstsq(A,b,rcond=1e-4)[0]; iu=np.triu_indices(na); h=np.zeros((na,na)); h[iu]=x[1:1+len(iu[0])]; h=h+h.T-np.diag(np.diag(h)); g=x[1+len(iu[0]):].reshape((na,)*4)
    s=fci.direct_spin1.FCI(); s.pspace_size=1000; s.nroots=8; e,_=s.kernel(h,g,na,(ne//2,ne//2)); return x[0]+np.array(e),np.std(A@x-b)*27.2114
if __name__=='__main__':
    R=1.6 if len(sys.argv)<4 else float(sys.argv[3]); one=f'H 0 0 0; H 0 0 {R}'; two=one+f'; H 50 0 0; H 50 0 {R}'
    # neutral fragments and charge transfer, atom-like localised orbitals
    st=lambda n,m:list(itertools.combinations(range(n),m)); occ2=[(a,b) for a in st(4,2) for b in st(4,2)]; rng=np.random.default_rng(3); rng.shuffle(occ2)
    occ1=[]
    for a,b in occ2: occ1.append((tuple(i for i in range(2) if i<sum(q<2 for q in a)),tuple(i for i in range(2) if i<sum(q<2 for q in b))))
    for mode in('haar','local'):
        for seed in(1,2): e1,r1=run(one,2,2,mode,occ1 if mode=='local' else [((0,),(0,)),((0,1),())],seed); e2,r2=run(two,4,4,mode,occ2 if mode=='local' else [((0,1),(0,1)),((0,1,2),(0,))],seed); print(f'{XC} {mode:5s} seed {seed} N={NS}: E(AB)-2E(A) = {(e2[0]-2*e1[0])*27.2114:+.3f} eV | lowest local excitation: alone {(e1[1]-e1[0])*27.2114:.3f}, in pair {(e2[1]-e2[0])*27.2114:.3f} | fit rms {r1:.3f} {r2:.3f} eV',flush=True)
