"""One range-separated functional for A and B: short range = srLDA x+c at the on-top spin polarisation, long range (erf(mu r)/r) = exact exchange + two-site static term (+ the oscillator field of A).
HF orbitals, MU=0.5. ZP: exponent in zeta=(-dPi/Pi0)^ZP; 0.5 = on-top translation, 1 = unpaired-electron fraction of the exact two-site state. kcal/mol or eV; no fit."""
import os; from a_rsh import L,lda,ctypes; import a_rsh; import b2_lib,sys,numpy as np; from b2_lib import *; from b3_weights import mk; from b_bond import B,AT
ZP=float(os.environ.get('ZP','0.5')); MU=float(os.environ.get('MU','0.5')); b2_lib.share=mk(os.environ.get('W','fluct')); SRPBE=int(os.environ.get('GGA','0'))
def G(x):
    """slope function of the UNPAIRED part of the on-top deficit: the exact dimer gives -x^2/(1+x^2); second-order (dynamic) pairs do not count"""
    x=np.abs(np.asarray(x,float)); y=np.arange(0,28,.1); w=np.full(len(y),.1); w[0]=.05; c=1/np.cosh(y)**2; z=.5*x[...,None]*c; q=1+z*z
    return 2*(w*c*(-2*z*z/q**2-.5*z*z/q)).sum(-1)
if os.environ.get('AMP')=='G': b2_lib.dF=G
def ldac_pol(n,z):   # PMGB06 long-range c, polarised
    p=ctypes.c_void_p(L.xc_func_alloc()); assert L.xc_func_init(p,590,2)==0; L.xc_func_set_ext_params(p,(ctypes.c_double*1)(MU)); r=np.ascontiguousarray(np.array([n*(1+z)/2,n*(1-z)/2]).T); o=np.zeros(len(n)); d=ctypes.POINTER(ctypes.c_double); L.xc_lda_exc(p,ctypes.c_size_t(len(n)),r.ctypes.data_as(d),o.ctypes.data_as(d)); return o
def srx(n): return lda(546,np.maximum(n,1e-14),MU)
def sr_exc(n,z):
    a,b=n*(1+z)/2,n*(1-z)/2; ex=a*srx(2*a)+b*srx(2*b); ec=dft.libxc.eval_xc(',pw',(a,b),spin=1,deriv=0)[0]-ldac_pol(n,z); return ex,n*ec
def grid(mol,lv=2): g=dft.gen_grid.Grids(mol); g.level=lv; g.build(); return g.coords,g.weights
def eatom(z,bas):
    mol=gto.M(atom=z,basis=bas,spin=AT[z],verbose=0); m=scf.UHF(mol).newton(); m.kernel(); d=np.array(m.make_rdm1()); K=m.get_k(mol,d)-m.get_k(mol,d,omega=MU); r,w=grid(mol); ao=mol.eval_gto('GTOval_sph',r); na,nb=[np.einsum('gp,pq,gq->g',ao,x,ao) for x in d]; n=np.maximum(na+nb,1e-14); x,c=sr_exc(n,np.clip((na-nb)/n,-1+1e-9,1-1e-9)); return m.e_tot+.5*np.einsum('sij,sij',K,d)+(w*(x+c)).sum()
def emol(mol,nc):
    m=scf.RHF(mol); m.max_cycle=200; m.kernel(); D=m.make_rdm1(); C=m.mo_coeff; base=m.e_tot+.25*np.einsum('ij,ij',m.get_k(mol,D)-m.get_k(mol,D,omega=MU),D)
    k0=ao2mo.kernel
    def kl(mol_,*a,**k):
        with mol_.with_range_coulomb(MU): return k0(mol_,*a,**k)
    ao2mo.kernel=kl
    try: t,mn,P,CO,CV,dm=static2(mol,m,C,nc)
    finally: ao2mo.kernel=k0
    r,w=grid(mol); E=np.zeros(2)
    for a in range(0,len(w),4000):
        ao=mol.eval_gto('GTOval_sph',r[a:a+4000]); ww=w[a:a+4000]; n=np.maximum(np.einsum('gp,pq,gq->g',ao,dm,ao),1e-14); f=np.einsum('gi,ga->gia',ao@CO,ao@CV).reshape(len(ww),-1); d=np.einsum('gp,gp->g',f@P,f); z=np.clip(-d/(n*n/4),0,1-1e-9)**ZP; z[n<1e-9]=0; x,c=sr_exc(n,z); x0,c0=sr_exc(n,0*n); E+=[(ww*(x+c)).sum(),(ww*(x0+c0)).sum()]
    return base+t+E[0],base+E[1],t,m.e_tot
if __name__=='__main__':
    bas=os.environ.get('BAS','cc-pvtz')
    if sys.argv[1]=='N2':
        a=2*eatom('N',bas)
        for R in sys.argv[2].split(','): e,e0,t,h=emol(gto.M(atom=f'N 0 0 0;N 0 0 {R}',basis=bas,verbose=0),2); print(f'N2 {R} {bas}: RSHLDA {(e0-a)*27.2114:7.2f} | +static, on-top sr {(e-a)*27.2114:7.2f} eV',flush=True)
    else:
        for s in sys.argv[1].split(','):
            geo,nc,ref=B[s]; mol=gto.M(atom=geo,basis=bas,verbose=0); a=sum(eatom(mol.atom_symbol(i),bas) for i in range(mol.natm)); e,e0,t,h=emol(mol,nc); print(f'{s:5s} ref {ref:6.1f} | RSHLDA {(a-e0)*627.5:6.1f} | +static lr, on-top sr {(a-e)*627.5:6.1f} (static {-t*627.5:5.1f})',flush=True)
