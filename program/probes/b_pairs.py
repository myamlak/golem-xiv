"""Pair-lattice requantised KS. Active electrons = P pairs, pair i in its own 2 orbitals (UNOs of a broken-symmetry UKS).
Classical phase space = product over pairs (and spins) of spheres; E_KS sampled there and projected on
 E = E0 + sum_i a_i.c_i + sum_i intra_i + sum_{i<j} [C_ij c_i c_j + S_ij s_i.s_j]  (c,s = charge/spin bilinears x,z,1),
the spin part completed to a spin-rotation-invariant operator. Measure is a product: exactly additive for separated fragments."""
import sys,itertools,numpy as np
from pyscf import gto,scf,dft,mcscf,mrpt,ao2mo
Ha=27.2114
class Efun:
    def __init__(s,mol,xc,Cc,Ca,level=1):
        mf=dft.UKS(mol); mf.xc=xc; mf.grids.level=level; mf.grids.build(); ni=s.ni=mf._numint; s.xc=xc; s.k=Ca.shape[1]
        om,al,hy=ni.rsh_and_hybrid_coeff(xc); dc=2*Cc@Cc.T; h=mf.get_hcore()
        eri=ao2mo.restore(1,mol.intor('int2e',aosym='s8'),mol.nao); eK=hy*eri
        if abs(om)>1e-9:
            with mol.with_range_coulomb(om): eK=eK+(al-hy)*ao2mo.restore(1,mol.intor('int2e',aosym='s8'),mol.nao)
        J=np.einsum('pqrs,rs->pq',eri,dc); K=np.einsum('prqs,rs->pq',eK,dc)
        s.e0=mol.energy_nuc()+np.sum(dc*(h+.5*J-.25*K)); s.h=Ca.T@(h+J-.5*K)@Ca
        t=lambda E:np.einsum('pqrs,pi,qj,rk,sl->ijkl',E,Ca,Ca,Ca,Ca,optimize=True); s.gJ=t(eri); s.gK=t(eK)
        ao=ni.eval_ao(mol,mf.grids.coords,deriv=1); s.w=mf.grids.weights; p=[a@Ca for a in ao]; s.iu=np.triu_indices(s.k)
        s.P=np.array([(1 if a==b else 2)*np.array([p[0][:,a]*p[0][:,b]]+[p[j][:,a]*p[0][:,b]+p[0][:,a]*p[j][:,b] for j in(1,2,3)]) for a,b in zip(*s.iu)]); s.rc=.5*ni.eval_rho(mol,ao,dc,xctype='GGA')
    def __call__(s,D):
        Dt=D[0]+D[1]; e=s.e0+np.sum(s.h*Dt)+.5*np.einsum('pqrs,pq,rs',s.gJ,Dt,Dt)-.5*sum(np.einsum('prqs,pq,rs',s.gK,d,d) for d in D)
        r=np.array([s.rc+np.tensordot(d[s.iu],s.P,1) for d in D]); return e+float((s.ni.eval_xc_eff(s.xc,r,deriv=0,xctype='GGA')[0]*(r[0,0]+r[1,0])*s.w).sum())
def local_ops():
    # 2 orbitals x 2 spins, JW; restrict to N=2 (6 states)
    a=np.array([[0,1],[0,0.]]); z=np.diag([1.,-1]); I=np.eye(2); an=[]
    for i in range(4): 
        m=np.eye(1)
        for j in range(4): m=np.kron(m,z if j<i else a if j==i else I)
        an.append(m)   # order: 0a 1a 0b 1b
    keep=[i for i in range(16) if bin(i).count('1')==2]; tau=[np.eye(2),np.array([[0,1],[1,0.]]),np.diag([1.,-1])]
    def B(o,sp): # sum o_pq sp_ss' a+_ps a_qs'
        M=sum(o[p,q]*sp[s,t]*an[p+2*s].T@an[q+2*t] for p in range(2) for q in range(2) for s in range(2) for t in range(2)); return M
    r=lambda M:M[np.ix_(keep,keep)]; sg=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    c=[B(t,np.eye(2)) for t in tau]; s=[[B(t,x) for x in sg] for t in tau]
    # intra: normal-ordered symmetric two-electron tau^m(1)tau^n(2)
    intra={}
    for m in(1,2):
        for n in range(m,3): 
            q=.5*(c[m]@c[n]+c[n]@c[m])-.5*B(tau[m]@tau[n]+tau[n]@tau[m],np.eye(2)); intra[m,n]=r(q)
    return [r(x) for x in c],[[r(x) for x in y] for y in s],intra
c_,s_,in_=local_ops()
def features(st):
    # st: per pair (kind, va, vb): bloch 3-vectors (1,x,z)*N per spin
    P=len(st); f=[1.]
    for A,B in st: f+=[A[1]+B[1],A[2]+B[2]]
    for A,B in st:
        for m in(1,2):
            for n in range(m,3): f.append(A[m]*B[n]+A[n]*B[m] if A[0]==1 else (-2. if m==n else 0.))  # <tau tau> in the triplet: -1 each spatially ->2*(-1)
    for i in range(P):
        for j in range(i):
            for m in range(3):
                for n in range(3):
                    if m or n: 
                        f.append((st[i][0][m]+st[i][1][m])*(st[j][0][n]+st[j][1][n]))
                    f.append((st[i][0][m]-st[i][1][m])*(st[j][0][n]-st[j][1][n]))
    return f
def operators(P):
    n=6; I=np.eye(n); 
    def emb(d):
        M=np.eye(1)
        for i in range(P): M=np.kron(M,d.get(i,I))
        return M
    O=[emb({})]
    for i in range(P): O+=[emb({i:c_[1]}),emb({i:c_[2]})]
    for i in range(P):
        for m in(1,2):
            for k in range(m,3): O.append(emb({i:in_[m,k]}))
    for i in range(P):
        for j in range(i):
            for m in range(3):
                for k in range(3):
                    if m or k: O.append(emb({i:c_[m],j:c_[k]}))
                    O.append(sum(emb({i:s_[m][x],j:s_[k][x]}) for x in range(3)))
    return O
def solve(E,P,ns=1200,beta=0.,seed=0,ptrip=.35):
    rng=np.random.default_rng(seed); X=[];y=[]; 
    for q in range(ns):
        D=np.zeros((2,2*P,2*P)); st=[]; kinds=[0]*P
        if P>1 and rng.random()<ptrip:
            i,j=rng.permutation(P)[:2]; kinds[i],kinds[j]=1,-1
        for i in range(P):
            sl=slice(2*i,2*i+2)
            if kinds[i]==0:
                v=[]
                for s in range(2):
                    t=rng.uniform(0,2*np.pi); D[s,sl,sl]=.5*np.array([[1+np.cos(t),np.sin(t)],[np.sin(t),1-np.cos(t)]]); v.append(np.array([1,np.sin(t),np.cos(t)]))
                st.append(v)
            else:
                s=0 if kinds[i]==1 else 1; D[s,sl,sl]=np.eye(2); v=[np.zeros(3),np.zeros(3)]; v[s]=np.array([2.,0,0]); st.append(v)
        X.append(features(st)); y.append(E(D))
    X=np.array(X);y=np.array(y); w=np.exp(-.5*beta*(y-y.min())); sol=np.linalg.lstsq(X*w[:,None],y*w,rcond=1e-9)[0]; rms=np.sqrt(np.average((X@sol-y)**2,weights=w**2))
    H=sum(a*o for a,o in zip(sol,operators(P))); e=np.linalg.eigvalsh(H); return e,rms,y.min()
def uno(mol,xc,guess):
    m=dft.UKS(mol); m.xc=xc; m.grids.level=2; m.max_cycle=200; m.kernel(dm0=guess); 
    if not m.converged: m=m.newton(); m.kernel(m.mo_coeff,m.mo_occ)
    S=m.get_ovlp(); D=sum(m.make_rdm1()); w,U=np.linalg.eigh(S); h=U*np.sqrt(w)@U.T; hi=U/np.sqrt(w)@U.T; n,V=np.linalg.eigh(-(h@D@h)); return m,-n,hi@V
