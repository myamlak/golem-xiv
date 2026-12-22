"""Static functional plus its own on-top pair density.
Hellmann-Feynman: adding a contact interaction between opposite spins changes K_{ia,jb} by phi_i phi_b phi_j phi_a at r, so
dPi(r) = sum_{ia,jb} (dE_static/dK)_{ia,jb} phi_i phi_a phi_j phi_b (r), and Pi(r) = n(r)^2/4 + dPi(r).
The dynamic term is an ordinary semilocal functional at spin polarisation zeta = sqrt(1 - Pi/(n^2/4))."""
from b_lib import *
def dF(x,h=1e-4): x=np.maximum(x,1e-10); return (F(x*(1+h))-F(x*(1-h)))/(2*x*h)
def core2(D,K,wmin=1e-3):
    w,Q=np.linalg.eigh((D+D.T)/2); mn=w[0]; w=np.maximum(w,wmin); Kt=Q.T@K@Q; t=0; P=np.zeros_like(K)
    for u,q in zip(np.r_[0,U_],np.r_[U_[0],WU]):
        g=np.sqrt(2*w/(w*w+u*u)); s,V=np.linalg.eigh(g[:,None]*Kt*g[None]); t+=q/np.pi*(np.sign(s)*F(abs(s))).sum(); V=g[:,None]*V; P+=q/np.pi*(V*dF(abs(s)))@V.T
    return t,mn,Q@P@Q.T
def static2(mol,m,C,nc,xc='pbe,',grid=None):
    no=mol.nelectron//2-nc; dm=2*C[:,:no+nc]@C[:,:no+nc].T; k=dft.RKS(mol); k.xc=xc; k.grids.level=1; g0=k.grids if grid is None else grid
    if g0.coords is None: g0.build()
    Fk=m.get_hcore()+m.get_j(mol,dm)+k._numint.nr_rks(mol,g0,xc,dm)[2]
    CO=C[:,:no+nc]; CV=C[:,no+nc:]; e,u=np.linalg.eigh(CO.T@Fk@CO); CO=(CO@u)[:,nc:]; eo=e[nc:]; ev,u=np.linalg.eigh(CV.T@Fk@CV); CV=CV@u; S=mol.intor('int1e_ovlp')
    if mol.basis=='sto-3g': T=sq(S); fr=[list(range(a,b)) for _,_,a,b in mol.aoslice_by_atom()]
    else: iao=lo.vec_lowdin(lo.iao.iao(mol,C[:,:no+nc]),S); T=iao.T@S; fr=[list(range(a,b)) for _,_,a,b in lo.iao.reference_mol(mol).aoslice_by_atom()]
    Wo,Wv=share(T@CO,fr),share(T@CV,fr); nv=CV.shape[1]
    K=np.einsum('ibja->iajb',ao2mo.kernel(mol,(CO,CV,CO,CV),compact=False).reshape(no,nv,no,nv)).reshape(no*nv,-1); D=np.diag((ev[None]-eo[:,None]).ravel())
    W=np.kron(sq(Wo),sq(Wv)); t,mn,P=core2(D,W@K@W); return t,mn,W@P@W,CO,CV,dm
def dyn(mol,P,CO,CV,dm,xcs=(',lyp',',pbe'),level=3):
    """returns [E_c with zeta_eff], [E_c unpolarised], int dPi, int Pi0"""
    g=dft.gen_grid.Grids(mol); g.level=level; g.build(); ni=dft.numint.NumInt(); E=np.zeros((2,len(xcs))); I=np.zeros(2)
    for a in range(0,len(g.weights),4000):
        w=g.weights[a:a+4000]; ao=ni.eval_ao(mol,g.coords[a:a+4000],deriv=1); r=ni.eval_rho(mol,ao,dm,xctype='GGA'); n=np.maximum(r[0],1e-14)
        o=ao[0]@CO; v=ao[0]@CV; f=np.einsum('gi,ga->gia',o,v).reshape(len(w),-1); d=np.einsum('gp,gp->g',f@P,f); p0=n*n/4; I+=[(w*d).sum(),(w*p0).sum()]
        z=np.sqrt(np.clip(-d/p0,0,1)); z[n<1e-9]=0; z=np.minimum(z,1-1e-9)
        for j,x in enumerate(xcs):
            E[0,j]+=(w*n*ni.eval_xc(x,(r*(1+z)/2,r*(1-z)/2),spin=1,deriv=0)[0]).sum(); E[1,j]+=(w*n*ni.eval_xc(x,r,spin=0,deriv=0)[0]).sum()
    return E[0],E[1],I
