"""Same geometry and basis as c_bench.py: SA-CASSCF + SC-NEVPT2 singlets, doubles weight in the CASSCF CI vector (natural/canonical order)."""
import sys,time,re; from pyscf import gto,scf,mcscf,mrpt,fci,dft; import numpy as np
src=open('c_bench.py').read(); i=src.index('G={'); j=src.index('n,xc='); exec(src[i:j])
Ha=27.2114; n=sys.argv[1]; at,bas,_,tbe=G[n]; cas={'Be':(2,4,8),'HNO':(4,3,4),'CH2O':(4,3,6),'ethylene':(2,2,3),'cyclobutadiene':(4,4,5),'glyoxal':(4,3,5),'butadiene':(4,4,4)}[n]
nel,no,nr=cas; t=time.time(); mol=gto.M(atom=at,basis=bas,verbose=0); mf=scf.RHF(mol).run()
ks=dft.RKS(mol,xc='lc_blyp'); ks.kernel(); nocc=mol.nelectron//2; mo=ks.mo_coeff
# start: NTOs of the two lowest triplet TDA states (same automatic choice as the method)
td=ks.TDA(); td.singlet=False; td.nstates={'Be':3,'ethylene':1}.get(n,2); td.kernel(); Do=sum(x@x.T for x,_ in td.xy); Dv=sum(x.T@x for x,_ in td.xy)
if n=='butadiene':
    lab=mol.ao_labels(fmt=None); pi=np.array([l[3] in('x','xy','xz') for l in lab]); w=(mo[pi]**2).sum(0)/(mo**2).sum(0); ix=[k for k in range(len(w)) if w[k]>.99]; act=[k for k in ix if k<nocc][-2:]+[k for k in ix if k>=nocc][:2]; rest=[k for k in range(len(w)) if k not in act]; o=[k for k in rest if k<nocc]; v=[k for k in rest if k>=nocc]; mo=mo[:,o+act+v]
else:
    Uo=np.linalg.eigh(Do)[1]; Uv=np.linalg.eigh(-Dv)[1]; mo=np.hstack([mo[:,:nocc]@Uo,mo[:,nocc:]@Uv])
mc=mcscf.CASSCF(mf,no,nel); mc.fix_spin_(ss=0); mc=mc.state_average_([1/nr]*nr); mc.fcisolver.nroots=nr; mc.max_cycle_macro=60; mc.kernel(mo)
ci=mcscf.CASCI(mf,no,nel); ci.fix_spin_(ss=0); ci.fcisolver.nroots=nr; ci.kernel(mc.mo_coeff); E=[]
for r in range(nr):
    c=ci.ci[r]; st=fci.cistring.make_strings(range(no),nel//2); nx=np.array([bin(int(x)&~int(st[0])).count('1') for x in st]); R=nx[:,None]+nx; E.append((ci.e_tot[r],ci.e_tot[r]+mrpt.NEVPT(ci,root=r).kernel(),(c[R==2]**2).sum(),fci.spin_op.spin_square0(c,no,(nel//2,nel//2))[0]))
print(n,'TBE',tbe,'conv',mc.converged,'|',' '.join(f'CAS {(e-E[0][0])*Ha:.2f} NEVPT2 {(p-E[0][1])*Ha:.2f} [2x {d:.2f}]' for e,p,d,s in E[1:] if s<.1),f'{time.time()-t:.0f}s',flush=True)
