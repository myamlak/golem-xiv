"""Euler-Lagrange hypernetted-chain correlation functional, two-electron closed-shell atoms (one KS orbital).
S^-1 H1 S^-1 = H1 + 2 V (operators on sqrt(n) f, H1 sqrt(n) = 0, space orthogonal to sqrt(n));
V = sqrt(n n') g0 [ (1+G) lam v + (|d1 sqrt(1+G)|^2+|d2 sqrt(1+G)|^2)/2 ] + G w_I ,  g0 = 1/2,
w_I = -1/2 [X H1 (S-1) + (S-1) H1 X + X H1 X], X = 1 - S^-1 ;  G = (S-1)/(g0 sqrt(n n')).
E_c = int dlam 1/2 Tr[ sqrt(n) v sqrt(n') (S-1) ]. mode 'rpa' keeps only V = g0 lam v."""
import sys,numpy as np
def dvr(N,h):
    # Lagrange-Laguerre, regularised by x: functions f_i ~ x; standard Baye formulas
    x=np.polynomial.laguerre.laggauss(N)[0]; i=np.arange(N); sg=(-1.)**(i[:,None]-i)
    with np.errstate(divide='ignore'): T=sg*(x[:,None]+x)/(np.sqrt(np.outer(x,x))*(x[:,None]-x)**2)
    T[i,i]=-(x**2-2*(2*N+1)*x-4)/(12*x**2)*1.; T[i,i]=(4+(4*N+2)*x-x**2)/(12*x**2)
    D=sg*np.sqrt(x[:,None]/x)/(x[:,None]-x+np.eye(N)); D[i,i]=1/(2*x)   # <f_i|d/dx|f_j> at nodes for x-regularised functions
    # weights lambda_i: f_j(x_i)=lambda^-1/2 delta
    lam=np.exp(x)/x/ (1/np.ones(N)) ; import scipy.special as sp
    LN1=sp.eval_genlaguerre(N+1,0,x); lam=np.exp(x+np.log(x)-2*np.log(np.abs((N+1)*LN1)))
    return x*h,T/2/h**2,D/h,lam*h
def run(Z,orb,N=30,h=None,L=10,lams=5,mode='hnc',verbose=False,mix=.15,eps=1e-5):
    h=h or .35/Z*2*.5; r,T,D,w=dvr(N,h); c,z=np.array(orb).T
    norm=lambda z:2*z**1.5; R=(c*norm(z)*np.exp(-np.outer(r,z))).sum(1); dR=(-c*z*norm(z)*np.exp(-np.outer(r,z))).sum(1); ddR=(c*z*z*norm(z)*np.exp(-np.outer(r,z))).sum(1)
    q=np.sqrt((w*r*r*R*R).sum()); R/=q;dR/=q;ddR/=q; Vb=.5*(ddR+2*dR/r)/R; sn=np.sqrt(2/(4*np.pi))*R; g0=.5
    t,wt=np.polynomial.legendre.leggauss(2*L+4); P=np.array([np.polynomial.legendre.legval(t,np.eye(2*L+1)[l]) for l in range(2*L+1)]); dP=np.array([np.polynomial.legendre.legval(t,np.polynomial.legendre.legder(np.eye(2*L+1)[l])) if l else 0*t for l in range(2*L+1)])
    m=np.outer(r*np.sqrt(w),r*np.sqrt(w)); nn=np.outer(sn,sn); rl=np.minimum.outer(r,r); rg=np.maximum.outer(r,r)
    vl=np.array([4*np.pi/(2*l+1)*rl**l/rg**(l+1) for l in range(2*L+1)]); vx=np.einsum('l,lij,lx->ijx',(2*np.arange(2*L+1)+1)/(4*np.pi),vl,P)
    H=[];B=[]
    for l in range(L+1):
        h1=T+np.diag(Vb+l*(l+1)/2/r**2); 
        if l==0: u0=r*np.sqrt(w)*R; u0/=np.linalg.norm(u0); e,U=np.linalg.eigh(h1); drift=e[0]; Q=np.linalg.svd(np.eye(N)-np.outer(u0,u0))[0][:,:N-1]
        else: Q=np.eye(N)
        B.append(Q); H.append(Q.T@h1@Q)
    def sq(M,p): e,U=np.linalg.eigh((M+M.T)/2); return (U*np.maximum(e,1e-6)**p)@U.T
    Hh=[sq(x,.5) for x in H]; Hm=[sq(x,-.5) for x in H]; to=lambda K:np.array([2*np.pi*(K*P[l]*wt).sum(-1) for l in range(L+1)])*m; un=(2*np.arange(L+1)+1)/(4*np.pi)
    Dr=D  # derivative of u-type expansion
    x,wl=np.polynomial.legendre.leggauss(lams); x=(x+1)/2; wl=wl/2; Ec=0; el=np.zeros(L+1); W=None
    V=None; info=[]
    for lam,wla in zip(x,wl):
        base=np.array([g0*lam*nn*vl[l]*m for l in range(L+1)]); V=base.copy() if V is None else V*(lam/lp); lp=lam; wI=np.zeros_like(base)
        for it in range(1 if mode=='rpa' else 300):
            dS=[];wn=[];mA=9e9
            for l in range(L+1):
                A=Hh[l]@(H[l]+2*B[l].T@V[l]@B[l])@Hh[l]; ee=np.linalg.eigvalsh(A)[0]; mA=min(mA,ee); S=Hh[l]@sq(A,-.5)@Hh[l]; I=np.eye(len(S)); X=I-Hm[l]@sq(A,.5)@Hm[l]; d=S-I
                dS.append(B[l]@d@B[l].T); a=X@H[l]@d; wn.append(B[l]@(-.5*(a+a.T+X@H[l]@X))@B[l].T)
            dS=np.array(dS); 
            if mode=='rpa': break
            Gl=dS/m/nn/g0; G=np.einsum('l,lij,lx->ijx',un,Gl,P[:L+1]); mk=nn/(nn+eps); G=np.clip(G,-1,3)*mk[:,:,None]; g=np.where(1+G>.2,1+G,.2*np.exp(np.clip((1+G)/.2-1,-3,0)))
            # radial derivative of G_l(r,r'): use u=r*sn*G representation for stability
            f=dS/np.sqrt(w)[None,:,None]/(r*np.sqrt(w))[None,None,:]/sn[None,None,:]/g0   # r*sn(r)*G_l
            coef=f*np.sqrt(w)[None,:,None]; df=np.einsum('ij,ljk->lik',D,coef)/np.sqrt(w)[None,:,None]
            dG=df/(r*sn)[None,:,None]-f*((sn+r*np.sqrt(2/(4*np.pi))*dR)/(r*sn)**2)[None,:,None]
            Gr=np.einsum('l,lij,lx->ijx',un,dG,P[:L+1]); Gt=np.einsum('l,lij,lx->ijx',un,Gl,dP[:L+1])*np.sqrt(1-t*t)
            Gr=Gr*mk[:,:,None];Gt=Gt*mk[:,:,None];kin=(Gr**2+Gt**2/r[:,None,None]**2)/(8*g); kin=kin+kin.transpose(1,0,2)
            wI=np.array(wn)/m; wx=np.einsum('l,lij,lx->ijx',un,wI,P[:L+1])
            Vn=base+to(nn[:,:,None]*g0*(G*lam*vx+kin)+G*wx); err=np.abs(Vn-V).max(); V=V+mix*(Vn-V)
            if verbose and it%20==0: print('  ',round(lam,2),it,err,'gmin',(1+G).min(),'gmax',(1+G).max(),'minA',mA,flush=True)
            if err<1e-7: break
        el+=wla*.5*(2*np.arange(L+1)+1)*np.array([(nn*vl[l]*m*dS[l]).sum() for l in range(L+1)]); info.append((it if mode=='rpa' or err<1e-7 else -it,float(1+(np.einsum('l,lii,l->i',un,dS/m/nn/g0,np.ones(L+1))[np.argmin(abs(r-1/Z))])) ))
    # dynamic polarisability at full coupling with the converged particle-hole interaction (l=1)
    bas=nn*vl[1]*m; dv=r*np.sqrt(w)*r*sn*np.sqrt(4*np.pi/3); u_,wu=np.polynomial.legendre.leggauss(24); uu=.8*(1+u_)/(1-u_); wu=wu*1.6/(1-u_)**2
    def c6(VV): A=Hh[1]@(H[1]+2*VV)@Hh[1]; o,U=np.linalg.eigh(A); f=U.T@(Hh[1]@dv); a=np.array([2*(f*f/(o+x*x)).sum() for x in uu]); return round(float(2*(f*f/o).sum()),3),round(float(3/np.pi*(wu*a*a).sum()),3)
    print('   alpha(0),C6: uncoupled',c6(0*bas),'| bare half coupling',c6(g0*bas),'| direct RPA',c6(bas),'|',mode,'V_ph',c6(V[1]/lam),flush=True) if Z==2 else None
    tail=el[-1]*sum((L+.5)**4/(l+.5)**4 for l in range(L+1,400))
    return el.sum(),el.sum()+tail,drift,info,el
if __name__=='__main__':
    He=[(.84289,1.45363),(.18159,2.91093)]
    N,L,eps,mix=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
    for Z,orb,nm in((2,He,'He'),(6,[(1.,6.)],'Z=6 bare 1s (perturbative limit about -0.0467+O(1/Z))')):
        for mode in('rpa','hnc'):
            E,Et,d,info,el=run(Z,orb,N=N,h=.24/Z,L=L,mode=mode,lams=6,mix=mix,eps=eps)
            print(f'{nm} {mode} N={N} L={L} eps={eps} mix={mix} Ec {E:.5f} extrap {Et:.5f} its,g(0) {[(a,round(b,2)) for a,b in info]} partial {np.round(el[:4],5)}',flush=True)
