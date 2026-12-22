"""Requantised KS with static screening by the inactive electrons.
Symbol: E[Da,Db] = E_KS (frozen inactive orbitals) - u^T (A+B)^-1 u, u = change of the inactive Fock (occ-virt) block
when the active density moves from the reference; (A+B) = KS orbital Hessian of the inactive space (exactly the
second-order relaxation energy a constrained-DFT calculation would give). Both parts are projected on a spin-free
1+2-body operator and diagonalised exactly."""
import sys,json,time; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
import numpy as np
from pyscf import gto,scf,dft,ao2mo
from bc_requant import spectrum
Ha=27.2114
def spinfree_design(k,Ds):
    iu=np.triu_indices(k); f=np.where(iu[0]==iu[1],1,2); npq=len(f); il=np.triu_indices(npq); rows=[]
    for Da,Db in Ds:
        Dt=Da+Db; G=np.einsum('pq,rs->pqrs',Dt,Dt)
        for d in (Da,Db): G=G-.5*(np.einsum('ps,rq->pqrs',d,d)+np.einsum('qs,rp->pqrs',d,d))
        g2=.5*G[iu[0],iu[1]][:,iu[0],iu[1]]*np.outer(f,f)
        rows.append(np.concatenate([[1.],Dt[iu]*f,g2[il]*np.where(il[0]==il[1],1,2)]))
    return np.array(rows),iu,il,npq
def unpack(sol,k,iu,il,npq):
    h=np.zeros((k,k)); h[iu]=sol[1:1+npq]; h=h+h.T-np.diag(np.diag(h))
    gg=np.zeros((npq,npq)); gg[il]=sol[1+npq:]; gg=gg+gg.T-np.diag(np.diag(gg))
    ix=np.zeros((k,k),int); ix[iu]=range(npq); ix=np.maximum(ix,ix.T); return h,gg[ix][:,:,ix]
def run(at,basis,xc,nel,k,nsamp=1500,seed=1,level=1,screen=True,save=None):
    mol=gto.M(atom=at,basis=basis,verbose=0); m=dft.RKS(mol); m.xc=xc; m.grids.level=level; m.conv_tol=1e-10; m.kernel(); ni=m._numint
    C=m.mo_coeff.copy(); no=mol.nelectron//2; moe=m.mo_energy.copy()
    if nel=='auto': C,moe,act,nel,k=auto_space(m,k,no)
    else: act=None
    lab=mol.ao_labels(fmt=None); pi=np.array([l[3] in('x','xy','xz') for l in lab])
    w=(C[pi]**2).sum(0)/(C**2).sum(0); idx=[i for i in range(len(w)) if w[i]>.99]
    if act is None: act=[i for i in idx if i<no][-nel//2:]+[i for i in idx if i>=no][:k-nel//2]
    occ=[i for i in range(no) if i not in act]; vir=[i for i in range(no,mol.nao) if i not in act]
    Ca=C[:,act]; D0=np.diag([1.]*(nel//2)+[0.]*(k-nel//2)); dc=2*C[:,occ]@C[:,occ].T
    om,al,hyb=ni.rsh_and_hybrid_coeff(xc); n=mol.nao
    eri=ao2mo.restore(1,mol.intor('int2e',aosym='s8'),n) if n<=90 else None
    if abs(om)>1e-10:
        with mol.with_range_coulomb(om): eriK=hyb*eri+(al-hyb)*ao2mo.restore(1,mol.intor('int2e',aosym='s8'),n)
    else: eriK=hyb*eri
    J=lambda d:np.einsum('pqrs,rs->pq',eri,d,optimize=True); K=lambda d:np.einsum('prqs,rs->pq',eriK,d,optimize=True)
    h=m.get_hcore(); ecore=mol.energy_nuc()+np.einsum('ij,ij',dc,h+.5*J(dc)-.25*K(dc)); h1=Ca.T@(h+J(dc)-.5*K(dc))@Ca
    t=lambda E,c1,c2,c3,c4:np.einsum('pqrs,pi,qj,rk,sl->ijkl',E,c1,c2,c3,c4,optimize=True)
    gJ=t(eri,Ca,Ca,Ca,Ca); gK=t(eriK,Ca,Ca,Ca,Ca)
    ao=ni.eval_ao(mol,m.grids.coords,deriv=1); wt=m.grids.weights; phi=np.array([a@Ca for a in ao]); iu=np.triu_indices(k)
    PP=[]
    for p,q in zip(*iu):
        f=1 if p==q else 2; PP.append(f*np.array([phi[0][:,p]*phi[0][:,q]]+[phi[j][:,p]*phi[0][:,q]+phi[0][:,p]*phi[j][:,q] for j in(1,2,3)]))
    PP=np.array(PP); npq=len(PP); rc=.5*ni.eval_rho(mol,ao,dc,xctype='GGA'); rng=np.random.default_rng(seed); Ds=[];e=[]
    for s in range(nsamp):
        sz=0 if s%2 else 2; na=(nel+sz)//2; nb=nel-na; D=[]
        for mm in(na,nb): Q=np.linalg.qr(rng.standard_normal((k,k)))[0][:,:mm]; D.append(Q@Q.T)
        Ds.append(D); Dt=D[0]+D[1]
        x=np.sum(h1*Dt)+.5*np.einsum('pqrs,pq,rs',gJ,Dt,Dt)-.5*sum(np.einsum('prqs,pq,rs',gK,d,d) for d in D)
        r=np.array([rc+np.tensordot(d[iu],PP,1) for d in D]); x+=float((ni.eval_xc_eff(xc,r,deriv=0,xctype='GGA')[0]*(r[0,0]+r[1,0])*wt).sum()); e.append(x)
    e=np.array(e); es=np.zeros(nsamp)
    if screen:
        # inactive orbital Hessian and active-inactive coupling, spin-resolved, reference kernel
        Co,Cv=C[:,occ],C[:,vir]; nov=len(occ)*len(vir); eo,ev=moe[occ],moe[vir]
        r0=.5*ni.eval_rho(mol,ao,m.make_rdm1(),xctype='GGA'); fx=ni.eval_xc_eff(xc,np.array([r0,r0]),deriv=2,xctype='GGA')[2]*wt
        po=[a@Co for a in ao]; pv=[a@Cv for a in ao]
        ov=np.array([np.einsum('gi,ga->gia',po[0],pv[0])]+[np.einsum('gi,ga->gia',po[j],pv[0])+np.einsum('gi,ga->gia',po[0],pv[j]) for j in(1,2,3)]).reshape(4,len(wt),nov)
        def fxc(s1,s2,A,B): # A,B (4,ng,n)
            X=np.einsum('xyg,yg...->xg...',fx[s1,:,s2],B,optimize=True); return np.einsum('xgi,xgj->ij',A,X,optimize=True)
        Jov=t(eri,Co,Cv,Co,Cv).reshape(nov,nov); Kab=t(eriK,Co,Co,Cv,Cv).transpose(0,2,1,3).reshape(nov,nov); Kb=t(eriK,Co,Cv,Co,Cv).transpose(0,3,2,1).reshape(nov,nov)
        dg=np.diag((ev[None]-eo[:,None]).ravel()); ff={(a,b):fxc(a,b,ov,ov) for a,b in((0,0),(0,1))}
        AB={}; same=dg+2*Jov+2*ff[0,0]-Kab-Kb; opp=2*Jov+2*ff[0,1]
        pq=PP.transpose(1,2,0); Jp=np.array([t(eri,Co,Cv,Ca,Ca)[:,:,p,q].ravel()*(1 if p==q else 2) for p,q in zip(*iu)]).T
        Kt=t(eriK,Co,Ca,Cv,Ca); Kp=np.array([(Kt[:,p,:,q]+(Kt[:,q,:,p] if p!=q else 0)).ravel() for p,q in zip(*iu)]).T
        us=Jp+fxc(0,0,ov,pq)-Kp; uo=Jp+fxc(0,1,ov,pq)
        # charge / spin combinations: alpha=beta reference
        Mc,Ms=same+opp,same-opp; uc,um=us+uo,us-uo
        Xc=uc.T@np.linalg.solve(Mc,uc); Xs=um.T@np.linalg.solve(Ms,um)
        for i,(Da,Db) in enumerate(Ds):
            c=((Da+Db)/2-D0)[iu]; s_=((Da-Db)/2)[iu]; es[i]=-2*(c@Xc@c+s_@Xs@s_)
    A,iu,il,npq=spinfree_design(k,Ds); out={}
    if save: np.savez(save,A=A,e=e,es=es,ecore=ecore,esc=m.e_tot,k=k,nel=nel)
    for tag,b in(('frozen',e),('screened',e+es)):
        sol=np.linalg.lstsq(A,b,rcond=1e-10)[0]; r=np.sqrt(((A@sol-b)**2).mean()); hh,g=unpack(sol,k,iu,il,npq)
        out[tag]=(r,spectrum(ecore+sol[0],hh,g,k,nel,10))
        if not screen: break
    return m.e_tot,out
def auto_space(m,nst,no,thr=0.12,kmax=5):
    '''active orbitals = state-averaged NTOs of the nst lowest triplet and nst lowest singlet TDA states with
    participation > thr; inactive blocks semicanonicalised. No user choice of orbitals or excitations.'''
    Do=0;Dv=0; print('TDA',end=' ')
    for sg in(False,True):
        td=m.TDA(); td.singlet=sg; td.nstates=nst; td.kernel(); print('S' if sg else 'T',np.round(np.array(td.e)*Ha,2),end=' ')
        for x,_ in td.xy: x=x/np.linalg.norm(x); Do=Do+x@x.T/2/nst; Dv=Dv+x.T@x/2/nst
    C=m.mo_coeff.copy(); F=np.diag(m.mo_energy); eo,Uo=np.linalg.eigh(-Do); ev,Uv=np.linalg.eigh(-Dv)
    no_a=max(1,int((-eo>thr).sum())); nv_a=max(1,int((-ev>thr).sum()))
    print('occ weights',np.round(-eo[:4],2),'virt',np.round(-ev[:4],2),f'-> ({2*no_a}e,{no_a+nv_a}o)',flush=True)
    def semi(U,na,f):
        A,B=U[:,:na],U[:,na:]; out=[]
        for X in(A,B):
            e,u=np.linalg.eigh(X.T@f@X); out.append((e,X@u))
        return out
    a,i=semi(Uo,no_a,F[:no,:no]); b,v=semi(Uv,nv_a,F[no:,no:])
    Co,Cv=C[:,:no],C[:,no:]; C=np.hstack([Co@i[1],Co@a[1],Cv@b[1],Cv@v[1]]); e=np.concatenate([i[0],a[0],b[0],v[0]])
    return C,e,list(range(no-no_a,no+nv_a)),2*no_a,no_a+nv_a
if __name__=='__main__':
    name,xc,basis,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
    G={'ethylene':('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321',2,2),
    'butadiene':('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;H 0 0.106 -2.696; H 0 -1.7 -1.827',4,4)}
    at,nel,k=G[name]; t0=time.time(); E,o=run(at,basis,xc,nel,k,seed=seed,nsamp=int(sys.argv[5]) if len(sys.argv)>5 else 1500,save=sys.argv[6] if len(sys.argv)>6 else None)
    for tag,(r,sp) in o.items():
        e0=sp[0]['e']; print(f"{name} {xc} seed{seed} {tag:8s} E0-ESCF {(e0-E)*Ha:+.2f} rms {r*Ha:.2f} | "+' '.join(f"{'SxTxQ'[x['mult']-1]}{(x['e']-e0)*Ha:.2f}[{x['w'][2]:.2f}]" for x in sp[1:8]),f'{time.time()-t0:.0f}s',flush=True)
