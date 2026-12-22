"""Sampling error of C: spread of excitation energies over independent point sets, random vs Sobol vs fixed design. LC-BLYP, screened."""
import sys,numpy as np,time; P='/mnt/project-files/dft-tddft/probes/'; sys.path.insert(0,P)
import bc_requant2 as B; from bc_requant import spectrum; from scipy.stats import qmc,norm; from c2_design import design
src=open(P+'bc_requant2.py').read().split("if __name__=='__main__':")[0]
src=src.replace("for mm in(na,nb): Q=np.linalg.qr(rng.standard_normal((k,k)))[0][:,:mm]; D.append(Q@Q.T)","D=SAMPLE(s,na,nb,k)").replace("mol.spin","mol.spin")
G=dict(globals()); exec(src,G)
def sob(d,n,seed): return norm.ppf(np.clip(qmc.Sobol(d,scramble=True,seed=seed).random(n),1e-12,1-1e-12))
name,xc=sys.argv[1:3]; 
M={'butadiene':('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;H 0 0.106 -2.696; H 0 -1.7 -1.827','6-31g',4,4),'CH2O':('C 0 0 0; O 0 0 1.208; H 0 0.949 -0.587; H 0 -0.949 -0.587','def2-svp','auto',2),'glyoxal':('C 0 0.763 0; C 0 -0.763 0; O 1.0325 1.388 0; O -1.0325 -1.388 0; H -0.998 1.234 0; H 0.998 -1.234 0','def2-svp','auto',2)}
at,bas,nel,k=M[name]; sets=[]   # (label, start, stop)
plan=[('random',n,s) for n in(256,1024) for s in range(4)]+[('sobol',n,s) for n in(256,1024) for s in range(4)]+[('ref',6144,99)]
pts=[]; cache={}
def build(k):
    i0=0
    for lab,n,s in plan:
        Z=np.random.default_rng(1000+s).standard_normal((n,2*k*k)) if lab=='random' else sob(2*k*k,n,s); pts.append((lab,n,i0,Z)); i0+=n
    d,r,c=design(k,ACT[0],1.5); pts.append(('design',len(d),i0,d)); return i0+len(d)
ACT=[None]; idx=[]
def SAMPLE(s,na,nb,k):
    if not pts: ACT[0]=na+nb; idx.append(build(k))
    for lab,n,i0,Z in pts:
        if i0<=s<i0+n:
            if lab=='design': return list(Z[s-i0])
            z=Z[s-i0].reshape(2,k,k); return [(lambda Q:Q@Q.T)(np.linalg.qr(z[j])[0][:,:m]) for j,m in((0,na),(1,nb))]
    raise StopIteration
G['SAMPLE']=SAMPLE; tot=sum(n for _,n,_ in plan)+{4:83,3:32}.get(k if nel!='auto' else 3,83)
t=time.time(); f=f'/tmp/w/c2_{name}.npz'
G['run'](at,bas,xc,nel,k,nsamp=tot,seed=1,save=f); z=np.load(f); A,b,k,nel=z['A'],z['e']+z['es'],int(z['k']),int(z['nel']); iu=np.triu_indices(k); npq=len(iu[0]); il=np.triu_indices(npq)
def spec(i0,n,wt=None):
    sol=np.linalg.lstsq(A[i0:i0+n],b[i0:i0+n],rcond=1e-9)[0]; h,g=B.unpack(sol,k,iu,il,npq); sp=spectrum(float(z['ecore'])+sol[0],h,g,k,nel,8); return np.array([(x['e']-sp[0]['e'])*27.2114 for x in sp[1:7]]),sp[0]['e'],[f"{'SxTxQ'[x['mult']-1]}[{x['w'][2]:.2f}]" for x in sp[1:7]]
R={}
for lab,n,i0,Z in pts: R.setdefault((lab,n),[]).append(spec(i0,n))
ref=R[('ref',6144)][0]; print(name,xc,f'{len(b)} energies {time.time()-t:.0f}s; reference',np.round(ref[0],3),ref[2])
for key,v in R.items():
    D=np.array([x[0]-ref[0] for x in v]); E=np.array([x[1]-ref[1] for x in v])*27.2114; print(f'{key[0]:7s} N={key[1]:5d}: max |dE_exc| {abs(D).max():.3f} eV, rms {np.sqrt((D**2).mean()):.3f} | ground state rms {np.sqrt((E**2).mean()):.3f}',flush=True)
