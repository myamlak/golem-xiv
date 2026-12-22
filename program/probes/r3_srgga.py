"""Short-range PBE: exchange = attenuated PBE hole (libxc gga_x_wpbeh, erfc(mu r)/r); correlation = Goll/Werner/Stoll 2005 form: PBE's H with eps_c -> short-range LDA and beta -> beta*(eps_sr/eps_full)^2.78. Spin polarised."""
import numpy as np, ctypes, b4_rsh as R
from a_rsh import L
from pyscf import dft
D=ctypes.POINTER(ctypes.c_double)
def srx_gga(n,s,mu):   # unpolarised energy per particle, s=|grad n|^2
    p=ctypes.c_void_p(L.xc_func_alloc()); assert L.xc_func_init(p,524,1)==0; L.xc_func_set_ext_params(p,(ctypes.c_double*1)(mu)); n=np.ascontiguousarray(np.maximum(n,1e-13)); s=np.ascontiguousarray(s); o=np.zeros_like(n); L.xc_gga_exc(p,ctypes.c_size_t(len(n)),n.ctypes.data_as(D),s.ctypes.data_as(D),o.ctypes.data_as(D)); return o
def exc(n,s,z,mu):
    """n, |grad n|^2, zeta (gradient of zeta neglected: each spin density is a fixed fraction)"""
    R.MU=mu; a,b=(1+z)/2,(1-z)/2; ex=n*a*srx_gga(2*a*n,4*a*a*s,mu)+n*b*srx_gga(np.maximum(2*b*n,1e-13),4*b*b*s,mu)
    e0=dft.libxc.eval_xc(',pw',(n*a,n*b),spin=1,deriv=0)[0]; es=np.minimum(e0-R.ldac_pol(n,z),-1e-14); q=np.clip(es/np.minimum(e0,-1e-14),0,1); be=.06672455060314922*q**2.78; ga=(1-np.log(2))/np.pi**2
    ph=((1+z)**(2/3)+(1-z)**(2/3))/2; kf=(3*np.pi**2*n)**(1/3); ks=np.sqrt(4*kf/np.pi); t2=s/(2*ph*ks*n)**2; A=be/ga/(np.expm1(np.minimum(-es/(ga*ph**3),500))+1e-30); y=A*t2; h=ga*ph**3*np.log1p(be/ga*t2*(1+y)/(1+y+y*y)); return ex,n*(es+h)
def cspin(n,s,z,mu): return exc(np.maximum(n,1e-13),s,z,mu)[1]
def ec1(n,s,z,mu):
    """one-electron-free correlation: Stoll partition; the same-spin parts are multiplied by 1-tau_W/tau. n total density, s |grad n|^2, z zeta; T=(tauW/tau up, down)"""
    a,b=(1+z)/2,(1-z)/2; e1=np.full_like(n,1-1e-9); ca=cspin(n*a,a*a*s,e1,mu); cb=cspin(n*b,b*b*s,e1,mu); return cspin(n,s,z,mu)-ca-cb,ca,cb

if __name__=='__main__':
    from pyscf import gto,scf; n=np.array([.01,.2,3.]); s=np.array([1e-4,.05,30.]); x,c=exc(n,s,0*n,1e-3); q=dft.libxc.eval_xc('pbe,',np.array([n,np.sqrt(s),0*n,0*n]))[0]; print('mu->0 x',x/n,q,' c',c/n,dft.libxc.eval_xc(',pbe',np.array([n,np.sqrt(s),0*n,0*n]))[0])
    for z,sp,ex_ in(('H',1,-.5),('He',0,-2.903724)):
        mol=gto.M(atom=z,basis='aug-cc-pvqz',spin=sp,verbose=0); m=scf.UHF(mol); m.kernel(); d=np.array(m.make_rdm1()); r,w=R.grid(mol,4); ao=mol.eval_gto('GTOval_sph_deriv1',r); f=lambda P:np.array([np.einsum('gp,pq,gq->g',ao[0],P,ao[0])]+[2*np.einsum('gp,pq,gq->g',ao[k],P,ao[0]) for k in(1,2,3)]); A,B=f(d[0]),f(d[1]); T=A+B; o=[]
        for mu in(.2,.3,.4,.5,.6,.7,.9):
            K=m.get_k(mol,d)-m.get_k(mol,d,omega=mu); x,c=exc(np.maximum(T[0],1e-13),(T[1:]**2).sum(0),np.clip((A[0]-B[0])/np.maximum(T[0],1e-13),-1+1e-9,1-1e-9),mu); o.append((m.e_tot+.5*np.einsum('sij,sij',K,d)+(w*(x+c)).sum()-ex_)*627.5)
        print(z,'error at mu .2 .3 .4 .5 .6 .7 .9:',np.round(o,2))
