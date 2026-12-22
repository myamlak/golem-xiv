"""Short-range term for A: E_sr = int [ n eps_c^PBE(n) - e_field(n,s) ], e_field = field energy density of a UNIFORM medium with the same n and s.
e_field(n,s) = s^(-5/2) f(16 pi n s^2)/(4 pi), one universal function; no parameter. Reuses energy() of a_field_smear by source patch."""
import re,sys,numpy as np,os
P='/mnt/project-files/dft-tddft/probes/'
# universal function: e = (1/2pi) int_-inf^inf du int d3k/(2pi)^3 1/2*... with W=1/(2s), x=4 pi n exp(-k^2 s)/(W^2+u^2); one harmonic mode per direction along k only
xg,wg=np.polynomial.legendre.leggauss(80); t=(1+xg)/2; q=6*t; wq=wg/2*6; v=t/(1-t); wv=wg/2/(1-t)**2
def f(y):  # y=16 pi n s^2 ; returns int_0^inf dv (1/pi) int q^2 dq/(2 pi^2) [ln(1+X)-X], X=y e^{-q^2}/(1+v^2)
    X=y*np.exp(-q*q)[:,None]/(1+v*v)[None]; return ((np.log1p(X)-X)*(wq*q*q)[:,None]*wv[None]).sum()/(2*np.pi**2)
yy=np.geomspace(1e-4,1e7,300); ly=np.log(yy); lf=np.log([-f(a) for a in yy])
def efield(n,s): return -np.exp(np.interp(np.log(np.clip(16*np.pi*n*s*s,1e-4,1e7)),ly,lf))/(2*np.pi)*s**-1.5/s   # u=v*W*... W=1/(2s): (1/2pi)*W*2*... = /(2 pi s)
src=open(P+'a_field_smear.py').read().split("if __name__=='__main__':")[0]
src=src.replace("    E=0; iso=[]","    r4=m._numint.eval_rho(mol,m._numint.eval_ao(mol,m.grids.coords[K],deriv=1),m.make_rdm1(),xctype='GGA'); ec=[float((w*n*m._numint.eval_xc(x_,r4,spin=0,deriv=0)[0]).sum()) for x_ in(',pbe',',lyp',',lda,pw')if x_!=',lda,pw']; lda=float((w*n*m._numint.eval_xc(',pw',n,spin=0,deriv=0)[0]).sum()); SR[0]=(ec[0],ec[1],lda,float((w*efield(n,ev.mean(1)/n)).sum()))\n    E=0; iso=[]")
SR=[None]; exec(src)
if __name__=='__main__':
    s,basis=sys.argv[1:3]; from ase.data.s22 import create_s22_system,data
    if s=='test':
        # consistency: direct numerical integral vs closed scaling form
        n,ss=.05,1.3; W=1/(2*ss); k=q/np.sqrt(ss); u=v*W; X=4*np.pi*n*np.exp(-k*k*ss)[:,None]/(W*W+u*u)[None]; d=((np.log1p(X)-X)*(wq/np.sqrt(ss)*k*k)[:,None]*(wv*W)[None]).sum()/(2*np.pi**2)/np.pi; print('direct',d,'scaled',efield(n,ss)); sys.exit()
    if s in('He','Ne','Ar','Be'):
        q_=energy([(s,(0,0,0),0)],basis); print(s,'field',round(q_[2],4),'e_field uniform',round(SR[0][3],4),'PBEc',round(SR[0][0],4),'total Ec',round(q_[2]+SR[0][0]-SR[0][3],4)); sys.exit()
    if s=='Ar2': pos=np.array([[0,0,0],[0,0,3.76]]); Z=['Ar','Ar']; na=1; ref=-.285
    else: A=create_s22_system(s); pos=A.positions; Z=A.get_chemical_symbols(); na=data[s]['dimer atoms'][0]; ref=data[s]['interaction energy CC']*23.0605
    N=len(Z); R=[]
    for real in(range(N),range(na),range(na,N)): e=energy([(Z[i],tuple(pos[i]),i not in real) for i in range(N)],basis); R.append(np.array([e[1],e[2],*SR[0]]))
    d=(R[0]-R[1]-R[2])*627.5; print(f'{s:22s} ref {ref:6.2f} | EXX {d[0]:7.3f} field {d[1]:7.3f} | PBEc {d[2]:7.3f} LYP {d[3]:7.3f} LDAc {d[4]:7.3f} e_unif {d[5]:7.3f} | EXX+field {d[0]+d[1]:7.3f} | +E_sr(PBE) {d[0]+d[1]+d[2]-d[5]:7.3f} | +E_sr(LDA) {d[0]+d[1]+d[4]-d[5]:7.3f}',flush=True)
