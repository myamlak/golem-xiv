"""Does the two-channel formula contain dispersion?  Two random polar dimers, no hopping between them, density-density coupling between their charges (dipole-dipole like).
Exact interaction energy beyond Hartree-Fock by full CI, compared with: two-channel functional; triplet only; charge channel in random-phase form with full weight (what A does)."""
import sys; n0,seed=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x','none','0']; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from r3_twochannel import *
rng=np.random.default_rng(seed); R=[]; ln=lambda s:np.log(np.maximum(1+s,1e-9))-s
def ev(h,g,no): E,O,V,D,K,S=channels(h,g,np.arange(len(h)),no,rng); I=np.eye(len(D)); X=exact(h,g,2*no); J=(S+K)/2; t=static(D,K,I,f2); return np.array([X-E,.75*t+.25*static(D,S,I,f2),t,.5*static(D,2*J,I,ln)])
def dim(U,t,d): h=np.array([[d/2,-t],[-t,-d/2]]); g=np.zeros((2,)*4); g[0,0,0,0]=g[1,1,1,1]=U; return h,g
while len(R)<n0:
    U,t,d=rng.uniform(1,8,2),rng.uniform(.6,1.4,2),rng.uniform(0,3,2); v=rng.uniform(.1,.6); a,b=dim(U[0],t[0],d[0]),dim(U[1],t[1],d[1]); H=np.zeros((4,4)); G=np.zeros((4,)*4); H[:2,:2],H[2:,2:]=a[0],b[0]; G[:2,:2,:2,:2],G[2:,2:,2:,2:]=a[1],b[1]
    for i in(0,1):
        for j in(2,3): s=v*(1 if i==j-2 else -1); G[i,i,j,j]=G[j,j,i,i]=s; H[i,i]-=s; H[j,j]-=s     # coupling of (n_i-1)(n_j-1)
    try: R.append(np.r_[ev(H,G,2)-ev(*a,1)-ev(*b,1),U.mean(),v])
    except Exception: continue
R=np.array(R); T=-R[:,0].mean(); print(f'n={n0} mean exact dispersion {-T:.4f}; ratio to exact (mean, 10%..90%): '+' | '.join(f'{l} {np.mean(R[:,i])/-T:.2f} ({np.quantile(R[:,i]/R[:,0],.1):.2f}..{np.quantile(R[:,i]/R[:,0],.9):.2f})' for i,l in((1,'two-channel'),(2,'triplet only'),(3,'charge RPA'))))
for lo,hi in((1,3),(3,5),(5,8)): s=R[(R[:,4]>lo)&(R[:,4]<hi)]; print(f' U {lo}-{hi}: n={len(s)} '+' '.join(f'{s[:,i].sum()/s[:,0].sum():.2f}' for i in(1,2,3)))
