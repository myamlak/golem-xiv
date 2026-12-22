"""A with rigorous range separation: short range (1-erf(mu r))/r by srLDA exchange+correlation, long range by exact exchange + oscillator field.
erf(mu r)/r in the field equation = extra Gaussian cloud variance 1/(4 mu^2). MU=0.5 (literature standard, not fitted). Fixed HF or PBE orbitals, counterpoise."""
import ctypes,glob,os,sys,numpy as np,pyscf; from pyscf import dft as _d
L=ctypes.CDLL(glob.glob(os.path.dirname(pyscf.__file__)+'/lib/deps/lib/libxc.so*')[0]); L.xc_func_alloc.restype=ctypes.c_void_p
def lda(id_,n,mu):
    p=ctypes.c_void_p(L.xc_func_alloc()); assert L.xc_func_init(p,id_,1)==0; L.xc_func_set_ext_params(p,(ctypes.c_double*1)(mu)); z=np.zeros_like(n); d=ctypes.POINTER(ctypes.c_double); n=np.ascontiguousarray(n)
    L.xc_lda_exc(p,ctypes.c_size_t(len(n)),n.ctypes.data_as(d),z.ctypes.data_as(d)); return z
def src_c(n): return pyscf.dft.libxc.eval_xc(',pw',n)[0]-lda(590,n,MU)   # libxc 590 is the LONG-range part: it vanishes for mu->0
P='/mnt/project-files/dft-tddft/probes/'; MU=float(os.environ.get('MU','0.5'))
src=open(P+'a_field_smear.py').read().split("if __name__=='__main__':")[0]
src=src.replace("dP=smooth(am,r,SM*s2)@U","dP=smooth(am,r,SM*s2+1/(4*MU*MU))@U").replace("    E=0; iso=[]","    D_=m.make_rdm1(); k0=hf.get_k(mol,D_); k1=scf.RHF(mol).get_k(mol,D_,omega=MU); SR[0]=(.25*np.einsum('ij,ij',k0-k1,D_)+float((w*n*(lda(546,n,MU)+lda(590,n,MU))).sum()),float((w*n*lda(590,n,MU)).sum()))\n    E=0; iso=[]")
src=src.replace('lda(590,n,MU)','src_c(n)'); SR=[None]; exec(src)
if __name__=='__main__':
    s,basis=sys.argv[1:3]
    if s=='test':
        n=np.array([.01,.1,1.]); print('x full LDA',-.75*(3/np.pi)**(1/3)*n**(1/3)); print('mu->0 x',lda(546,n,1e-4),'c',lda(590,n,1e-4),'PW92 c',pyscf.dft.libxc.eval_xc(',pw',n)[0]); print('mu=.5 x_sr',lda(546,n,.5),'c_sr',src_c(n)); sys.exit()
    from ase.data.s22 import create_s22_system,data
    if s=='Ar2': pos=np.array([[0,0,0],[0,0,float(ENV.get('RR','3.76'))]]); Z=['Ar','Ar']; na=1; ref=-.285
    else: A=create_s22_system(s); pos=A.positions; Z=A.get_chemical_symbols(); na=data[s]['dimer atoms'][0]; ref=data[s]['interaction energy CC']*23.0605
    N=len(Z); R=[]
    for real in(range(N),range(na),range(na,N)): e=energy([(Z[i],tuple(pos[i]),i not in real) for i in range(N)],basis); R.append(np.array([e[1],e[2],*SR[0]]))
    d=(R[0]-R[1]-R[2])*627.5; print(f'{s:22s} mu {MU} ref {ref:6.2f} | EXX {d[0]:7.3f} | sr-shift {d[2]:7.3f} (srLDAc {d[3]:6.3f}) | lr field {d[1]:7.3f} | RSH+field {d[0]+d[1]+d[2]:7.3f}',flush=True)
