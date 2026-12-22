"""Writes the reference data of the C++ tests: H2O at 1.5 A, cc-pVDZ. Raw little-endian doubles, one file per array."""
import sys,os; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes'); import b2_lib; from b2_lib import *; from b3_weights import mk
b2_lib.share=mk('fluct'); out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'correlation/tests/data'); os.makedirs(out,exist_ok=True); cap={}
c2=b2_lib.core2
_h=np.log(b2_lib.U_[1]/b2_lib.U_[0]); src=__import__('inspect').getsource(c2).replace("np.r_[U_[0],WU]","np.r_[U_[0]*%r/np.expm1(%r),WU]"%(_h,_h)); exec(src,b2_lib.__dict__); c2=b2_lib.core2   # flat tail below the lowest node summed exactly
def spy(D,K,**k): r=c2(D,K,**k); cap.update(D=np.diag(D),WKW=K,E=np.array([r[0]])); return r
b2_lib.core2=spy; sq0=b2_lib.sq; ws=[]
def sqspy(a): ws.append(a); return sq0(a)
b2_lib.sq=sqspy; mol=gto.M(atom='O 0 0 0; H 0 1.1859 0.9187; H 0 -1.1859 0.9187',basis='cc-pvdz',verbose=0); m=scf.RHF(mol).run(); t,mn,P,CO,CV,dm=static2(mol,m,m.mo_coeff,0); Wo,Wv=ws[-2:]; no,nv=len(Wo),len(Wv)
K=np.einsum('ibja->iajb',ao2mo.kernel(mol,(CO,CV,CO,CV),compact=False).reshape(no,nv,no,nv)).reshape(no*nv,-1); D=cap['D'].reshape(no,nv)
def save(n,a): np.asarray(a,'<f8').tofile(f'{out}/{n}.bin')
save('occupied_energies',-(D[:,0]-D[0,0])); save('virtual_energies',D[0]); save('occupied_sharing',Wo); save('virtual_sharing',Wv); save('interaction',K); save('energy',[t]); r,w=np.random.default_rng(3).normal(size=(20,3)),1; ao=mol.eval_gto('GTOval_sph',r); f=np.einsum('gi,ga->gia',ao@CO,ao@CV).reshape(20,-1); save('pair_products',f); save('pair_density_shift',np.einsum('gp,gp->g',f@P,f)); print(no,nv,t,mn,'pairs',no*nv,'rank',(np.linalg.eigvalsh(Wo)>1e-10).sum(),(np.linalg.eigvalsh(Wv)>1e-10).sum())
