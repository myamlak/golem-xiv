"""Requantised Kohn-Sham: spin-free active-space Hamiltonian from DIAGONAL KS energies only.
E_KS[Phi] = E_hyb-HF part (exactly 1+2-body) + E_xc^DFA[rho_Phi]. The DFA part is projected (least squares over random
active determinants, UKS-type, N_a=N_b sector plus the high-spin sector) on const + h_pq E_pq + 1/2 g_pqrs e_pqrs.
Diagonalising gives spin-pure ground, singly and doubly excited states. HF functional -> CASCI exactly."""
import sys, json, numpy as np
from pyscf import gto, scf, dft, fci, ao2mo
Ha=27.2114
def dfa_only(ni,xc):
    om,al,hyb=ni.rsh_and_hybrid_coeff(xc); return om,al,hyb
def requant(mol,xc,act,nel,mo,nsamp=600,seed=1,level=2,spins=None,wfun=None):
    """act: active MO indices, nel active electrons; mo: MO coefficients (all orbitals)."""
    mf=dft.UKS(mol); mf.xc=xc; mf.grids.level=level; mf.grids.build(); ni=mf._numint
    om,al,hyb=dfa_only(ni,xc); k=len(act); ncore=(mol.nelectron-nel)//2
    core=[i for i in range(mol.nao) if i not in act][:ncore]
    Cc,Ca=mo[:,core],mo[:,act]; dc=2*Cc@Cc.T
    # ---- exactly two-body part: T+V+Hartree+(hyb) exchange
    h=mol.intor('int1e_kin')+mol.intor('int1e_nuc')
    vj,vk=scf.hf.get_jk(mol,dc); 
    def K(d): 
        r=hyb*scf.hf.get_jk(mol,d)[1]
        if abs(om)>1e-10: r=r+(al-hyb)*scf.hf.get_jk(mol,d,omega=om)[1]
        return r
    kc=K(dc) if xc!='hf' else vk
    ecore=mol.energy_nuc()+np.einsum('ij,ji',dc,h+.5*vj-.25*kc); h1=Ca.T@(h+vj-.5*kc)@Ca
    eriJ=ao2mo.restore(1,ao2mo.kernel(mol,Ca),k)
    if abs(om)>1e-10:
        with mol.with_range_coulomb(om): eriLR=ao2mo.restore(1,ao2mo.kernel(mol,Ca),k)
        eriK=hyb*eriJ+(al-hyb)*eriLR
    else: eriK=(1. if xc=='hf' else hyb)*eriJ
    # E[Da,Db] exact part = ecore + h1.D + 1/2 D J D - 1/2 sum_s Ds K Ds
    # ---- DFA part on grid
    ao=ni.eval_ao(mol,mf.grids.coords,deriv=1); w=mf.grids.weights
    rc=ni.eval_rho(mol,ao,dc,xctype='GGA') if xc!='hf' else None
    phi=np.array([a@Ca for a in ao])
    rng=np.random.default_rng(seed); rows=[];rhs=[]
    iu=np.triu_indices(k); pairs=[(p,q) for p,q in zip(*iu)]; npq=len(pairs)
    spins=spins or [0,nel if nel<=k else 2*k-nel]
    ex=[]
    for n in range(nsamp):
        sz=spins[n%len(spins)]; na=(nel+sz)//2; nb=nel-na
        D=[]
        for m in (na,nb):
            Q=np.linalg.qr(rng.standard_normal((k,k)))[0][:,:m]; D.append(Q@Q.T)
        Da,Db=D; Dt=Da+Db
        # exact (screened-exchange-corrected) two-body design: need same functional form g with FULL exchange relation
        dv=np.array([Dt[p,q]*(1 if p==q else 2) for p,q in pairs])
        J=np.zeros((npq,npq))
        # E2 = 1/2 sum g_pqrs [Dt_pq Dt_rs - sum_s Ds_ps Ds_rq]
        G=np.einsum('pq,rs->pqrs',Dt,Dt)-np.einsum('ps,rq->pqrs',Da,Da)-np.einsum('ps,rq->pqrs',Db,Db)
        G=.5*G; G=G+G.transpose(1,0,2,3); G=G+G.transpose(0,1,3,2); G=.25*(G+G.transpose(2,3,0,1))/2
        g2=G[iu[0],iu[1]][:,iu[0],iu[1]]; f=np.array([1 if p==q else 2 for p,q in pairs]); g2=g2*np.outer(f,f)
        il=np.triu_indices(npq); r2=g2[il]*np.where(il[0]==il[1],1,2)
        rows.append(np.concatenate([[1.],dv,r2]))
        e=np.einsum('pq,pq',h1,Dt)+.5*np.einsum('pqrs,pq,rs',eriJ,Dt,Dt)-.5*sum(np.einsum('pqrs,ps,rq',eriK,d,d) for d in D)
        if xc!='hf':
            r=[]
            for d in D:
                t=phi[0]@d; rr=[.5*rc[0]+np.einsum('gi,gi->g',t,phi[0])]+[.5*rc[j]+2*np.einsum('gi,gi->g',t,phi[j]) for j in (1,2,3)]
                r.append(rr)
            r=np.array(r); exc=ni.eval_xc_eff(xc,r,deriv=0,xctype='GGA')[0]
            e+=float((exc*(r[0,0]+r[1,0])*w).sum())
        rhs.append(e)
    A=np.array(rows); b=np.array(rhs); W=np.ones(len(b)) if wfun is None else wfun(b)
    sol,_,rank,_=np.linalg.lstsq(A*W[:,None],b*W,rcond=1e-10); res=np.sqrt(np.average((A@sol-b)**2,weights=W**2))
    hh=np.zeros((k,k))
    for (p,q),x in zip(pairs,sol[1:1+npq]): hh[p,q]=hh[q,p]=x
    gg=np.zeros((npq,npq)); il=np.triu_indices(npq); gg[il]=sol[1+npq:]; gg=gg+gg.T-np.diag(np.diag(gg))
    g=np.zeros((k,)*4)
    for a,(p,q) in enumerate(pairs):
        for c,(r_,s) in enumerate(pairs):
            for P,Q in ((p,q),(q,p)):
                for R,S in ((r_,s),(s,r_)): g[P,Q,R,S]=gg[a,c]
    return ecore+sol[0],hh,g,res
def spectrum(ec,h,g,k,nel,nroots=10):
    s=fci.direct_spin1.FCI(); s.conv_tol=1e-10
    H=fci.direct_spin1.pspace(h,g,k,(nel//2,nel-nel//2),np=100000)[1]
    e,U=np.linalg.eigh(H); out=[]
    dim=fci.cistring.num_strings(k,nel//2)
    addr=fci.direct_spin1.pspace(h,g,k,(nel//2,nel-nel//2),np=100000)[0]
    for i in range(min(nroots,len(e))):
        c=np.zeros((dim,dim)); aa,bb=addr if isinstance(addr,tuple) else divmod(addr,dim); c[aa,bb]=U[:,i]
        ss=fci.spin_op.spin_square0(c,k,(nel//2,nel-nel//2))[0]
        # excitation-rank weights
        st=fci.cistring.make_strings(range(k),nel//2); ref=int(st[0])
        nx=np.array([bin(int(x)&~ref).count('1') for x in st]); R=nx[:,None]+nx[None,:]
        out.append(dict(e=ec+e[i],mult=int(round(np.sqrt(1+4*abs(ss)))),w=[float((c[R==j]**2).sum()) for j in range(3)]))
    return out
