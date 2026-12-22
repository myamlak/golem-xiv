"""TWO-COMPONENT version: equal-spin and opposite-spin pairs have separate G; charge and spin channels c=uu+ud, s=uu-ud.
Fermi hypernetted-chain Euler-Lagrange functional for closed-shell atoms, occupied HF orbitals only.
S^-1 H1 S^-1 = SF^-1 H1 SF^-1 + 2V;  SF = 1 - |gamma|^2/(2 sqrt(nn')), H1 = double-commutator kernel, H1 sqrt(n)=0.
d = SF^-1 (S-SF) SF^-1 = sqrt(nn') gF G ;  V = sqrt(nn') gF [(1+G) lam v + kinetic(sqrt(1+G))] + G w_I,
w_I = -1/2 [X H1 d + d H1 X + X H1 X], X = SF^-1 - S^-1;  Ec = int dlam 1/2 Tr[sqrt(n) v sqrt(n') (S-SF)].
One occupied orbital: SF = projector, gF = 1/2 (a_hnc_he.py). Only numerical knob: eps masks G where nn' is tiny."""
import sys,numpy as np
from a_hnc_he import dvr
from pyscf import gto,scf
def run(sym,N,h,L,eps,mix=.1,lams=6,modes=('rpa','hnc'),itmax=250):
    mol=gto.M(atom=sym+' 0 0 0',basis={sym:gto.uncontract(gto.basis.load('aug-cc-pvqz' if sym!='Be' else 'cc-pvqz',sym))},verbose=0); mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()
    r,T,D,w=dvr(N,h); lab=mol.ao_labels(fmt=None); ao=mol.eval_gto('GTOval',np.c_[0*r,0*r,r]); orbs=[]
    no=mol.nelectron//2; ang=np.array([k[2][-1] for k in lab]); i=0
    while i<no:   # shells by degeneracy; radial part from the z axis
        c=mf.mo_coeff[:,i]
        if sum(c[ang=='s']**2)>.5*sum(c**2): orbs.append((0,(ao@c)*np.sqrt(4*np.pi))); i+=1
        else: orbs.append((1,np.sqrt(sum(((ao@mf.mo_coeff[:,k])*np.sqrt(4*np.pi/3))**2 for k in range(i,i+3)))*np.sign((ao@mf.mo_coeff[:,i:i+3])@(ao@mf.mo_coeff[:,i:i+3])[3]))); i+=3
    orbs=[(l,R/np.sqrt((w*r*r*R*R).sum())) for l,R in orbs]; n=sum(2*(2*l+1)*R*R for l,R in orbs)/(4*np.pi); sn=np.sqrt(n); Ne=(4*np.pi*w*r*r*n).sum()
    t,wt=np.polynomial.legendre.leggauss(2*L+6); E=np.eye(2*L+1); lv=np.polynomial.legendre.legval
    P=np.array([lv(t,E[l]) for l in range(2*L+1)]); dP=np.array([lv(t,np.polynomial.legendre.legder(E[l])) if l else 0*t for l in range(2*L+1)])
    m=np.outer(r*np.sqrt(w),r*np.sqrt(w)); nn=np.outer(sn,sn); vl=np.array([4*np.pi/(2*l+1)*np.minimum.outer(r,r)**l/np.maximum.outer(r,r)**(l+1) for l in range(2*L+1)]); un=(2*np.arange(2*L+1)+1)/(4*np.pi)
    vx=np.einsum('l,lij,lx->ijx',un,vl,P); u=un[:L+1]; pj=lambda K:np.array([2*np.pi*(K*P[l]*wt).sum(-1) for l in range(L+1)])
    gam=sum(2*(2*l+1)/(4*np.pi)*np.outer(R,R)[:,:,None]*P[l] for l,R in orbs); gF=1-gam**2/(2*(nn**2)[:,:,None]); A0=nn[:,:,None]*gF
    SFk=pj(-gam**2/(2*nn[:,:,None]))*m; u0=r*np.sqrt(w)*sn; u0/=np.linalg.norm(u0); Vb=-(T@u0)/u0; H=[];B=[];SFi=[];SF=[]
    fn=lambda M,p:(lambda e,U:(U*np.maximum(e,1e-9)**p)@U.T)(*np.linalg.eigh((M+M.T)/2))
    for l in range(L+1):
        Q=np.linalg.svd(np.eye(N)-np.outer(u0,u0))[0][:,:N-1] if l==0 else np.eye(N); B.append(Q); H.append(Q.T@(T+np.diag(Vb+l*(l+1)/2/r**2))@Q); s=Q.T@(np.eye(N)+SFk[l])@Q; SF.append(s); SFi.append(np.linalg.inv(s))
    chk=(np.linalg.norm((np.eye(N)+SFk[0])@u0),min(np.linalg.eigvalsh(x)[0] for x in SF),np.linalg.eigvalsh(H[0])[0])
    Hh=[fn(x,.5) for x in H];Hm=[fn(x,-.5) for x in H];M0=[a@b@a for a,b in zip(SFi,H)]; x,wl=np.polynomial.legendre.leggauss(lams);x=(x+1)/2;wl=wl/2
    bare=pj(A0*vx)*m; mk=(nn/(nn+eps))[:,:,None]; dv=r*np.sqrt(w)*r*sn*np.sqrt(4*np.pi/3); q,wq=np.polynomial.legendre.leggauss(24); uu=.8*(1+q)/(1-q); wq=wq*1.6/(1-q)**2
    lgs=(sn+0); dln=np.gradient(np.log(sn),r)   # only for conversion of derivative of r*sn*G
    def c6(V1):
        A=Hh[1]@(M0[1]+2*V1)@Hh[1]; o,U=np.linalg.eigh(A); f=U.T@(Hh[1]@dv); a=np.array([2*(f*f/(o+y*y)).sum() for y in uu]); return round(float(2*(f*f/o).sum()),3),round(float(3/np.pi*(wq*a*a).sum()),3)
    out={'chk':chk,'N':Ne,'KS-L0 (alpha,C6)':c6(0*bare[1]),'dRPA':c6(nn*vl[1]*m)}
    gs=[np.maximum(1-gam**2/(nn**2)[:,:,None],0),1+0*gam]; As=[.5*nn[:,:,None]*g for g in gs]; bs=[pj(a*vx)*m for a in As]
    def chan(V,l):
        A=Hh[l]@(M0[l]+2*B[l].T@V@B[l])@Hh[l]; ev=np.linalg.eigvalsh(A)[0]; S=Hh[l]@fn(A,-.5)@Hh[l]; X=SFi[l]-Hm[l]@fn(A,.5)@Hm[l]; y=S-SF[l]; dd=SFi[l]@y@SFi[l]; a=X@H[l]@dd
        return [B[l]@z@B[l].T for z in(y,dd,-.5*(a+a.T+X@H[l]@X))]+[ev]
    for mode in modes:
        el=0;V=None;ok=True;mn=9.
        for lam,wa in zip(np.r_[x,1.],np.r_[wl,0]):
            base=[lam*b for b in bs]; V=[b.copy() for b in base] if V is None else [v_*lam/lp for v_ in V]; lp=lam
            for it in range(1 if mode=='rpa' else itmax):
                C=[chan(V[0][l]+V[1][l],l) for l in range(L+1)]; Z=[chan(V[0][l]-V[1][l],l) for l in range(L+1)]; dS=[c[0] for c in C]; mn=min(mn,min(z[3] for z in Z))
                if mode=='rpa': break
                er=0
                for k,sg in((0,1),(1,-1)):
                    d=np.array([(c[1]+sg*z[1])/2 for c,z in zip(C,Z)]); wI=np.array([(c[2]+sg*z[2])/2 for c,z in zip(C,Z)])
                    G=np.clip(np.einsum('l,lij,lx->ijx',u,d/m,P[:L+1])/np.maximum(As[k],1e-3*nn[:,:,None])*mk*(gs[k]/(gs[k]+1e-2)),-.98,3); g=1+G; Gl=pj(G)
                    f=Gl*(r*np.sqrt(w))[None,:,None]; df=np.einsum('ij,ljk->lik',D,f)/np.sqrt(w)[None,:,None]; dG=(df-Gl)/r[None,:,None]
                    Gr=np.einsum('l,lij,lx->ijx',u,dG,P[:L+1]); Gt=np.einsum('l,lij,lx->ijx',u,Gl,dP[:L+1])*np.sqrt(1-t*t)
                    kin=(Gr**2+(Gt/r[:,None,None])**2)/(8*g); kin=(kin+kin.transpose(1,0,2))*mk; wx=np.einsum('l,lij,lx->ijx',u,wI/m,P[:L+1])
                    Vn=base[k]+pj(As[k]*(G*lam*vx+kin)+G*wx)*m; er=max(er,np.abs(Vn-V[k]).max()); V[k]=V[k]+mix*(Vn-V[k])
                if not er<1e6: ok=False;break
                if er<1e-6: break
            else: ok=mode=='rpa' or er<1e-3
            if not ok: break
            el=el+wa*.5*(2*np.arange(L+1)+1)*np.array([(nn*vl[l]*m*dS[l]).sum() for l in range(L+1)])
        el=np.atleast_1d(el); tail=el[-1]*sum((L+.5)**4/(l+.5)**4 for l in range(L+1,400)); out[mode]=(round(float(el.sum()+tail),5),c6(V[0][1]+V[1][1]),'min spin eig %.3f'%mn) if ok else f'diverged at lambda {lam:.2f}, min spin eig {mn:.3f}'
    return out
if __name__=='__main__':
    a=sys.argv; o=run(a[1],int(a[2]),float(a[3]),int(a[4]),float(a[5])); print(a[1:],{k:(tuple(float('%.3g'%z) for z in v) if k=='chk' else v) for k,v in o.items()},flush=True)
