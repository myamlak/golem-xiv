from b_lib import *
from b_bond import atom,ec
import sys
w=sys.argv[1]
if w=='size':
    def E(geo,nc):
        mol=gto.M(atom=geo,basis='sto-3g',verbose=0); m=scf.RHF(mol).run(); return m.e_tot,static(mol,m,m.mo_coeff,nc)[0]
    for lab,f,g,na,nb in(('N2(1.7)+N2(1.7)',lambda z:f'N 0 0 {z}; N 0 1.7 {z}',lambda z:f'N 0 0 {z}; N 0 1.7 {z}',2,2),('N2(1.4)+H2(1.6)',lambda z:f'N 0 0 {z}; N 0 1.4 {z}',lambda z:f'H 0 0 {z}; H 0 1.6 {z}',2,0),('H2(3)+H2(3)',lambda z:f'H 0 0 {z}; H 0 3 {z}',lambda z:f'H 0 0 {z}; H 0 3 {z}',0,0)):
        a=E(f(0),na); b=E(g(30),nb); c=E(f(0)+'; '+g(30),na+nb); print(f'{lab}: HF nonadditivity {(c[0]-a[0]-b[0])*627.5:.4f} static {(c[1]-a[1]-b[1])*627.5:.4f} kcal/mol (static {a[1]*627.5:.1f}, {b[1]*627.5:.1f})')
if w=='n2':
    at=atom('N','cc-pvtz'); dm=None; print('N2 cc-pVTZ, eV rel. atoms: R | HF | HF+static | HF+static+LYP | NEVPT2 (earlier probe)')
    for R,ref in((1.1,-8.7),(1.4,-5.9),(1.8,-1.6),(2.4,-.1),(4.0,0.)):
        mol=gto.M(atom=f'N 0 0 0; N 0 0 {R}',basis='cc-pvtz',verbose=0); m=scf.RHF(mol); m.kernel(dm); dm=m.make_rdm1(); t=static(mol,m,m.mo_coeff,2)[0]; l=ec(mol,dm,',lyp',False); e=m.e_tot-2*at[0]
        print(f'{R:4.1f} | {e*27.2114:7.2f} | {(e+t)*27.2114:7.2f} | {(e+t+l-2*at[1])*27.2114:7.2f} | {ref}',flush=True)
if w=='uhf':
    for R in(1.1,1.4,1.7,2.,2.5,3.5):
        mol=gto.M(atom=f'N 0 0 0; N 0 0 {R}',basis='sto-3g',verbose=0); u=scf.UHF(mol); g=np.array(u.get_init_guess(key='atom')); a=np.zeros((2,10,10)); 
        for k,(x_,y_) in enumerate(((1.,0.),(0.,1.))):
            d=np.diag([1,1]+[x_]*3+[1,1]+[y_]*3).astype(float); a[k]=d
        u.max_cycle=500; Eu=u.newton().kernel(a); m=scf.RHF(mol).run(); mc=mcscf.CASCI(m,8,10); mc.fix_spin_(ss=0); X=mc.kernel()[0]; print(f'N2 sto-3g UHF(antiferro) {R} err {(min(Eu,m.e_tot)-X)*627.5:.1f}',flush=True)
if w=='h4':
    print('H4 rectangle 1.2708 x d (cc-pVDZ), kcal/mol error vs FCI: RHF | +static')
    for d in(.9,1.1,1.2,1.2708,1.35,1.6,2.2):
        mol=gto.M(atom=f'H 0 0 0; H 1.2708 0 0; H 0 {d} 0; H 1.2708 {d} 0',basis='cc-pvdz',verbose=0); m=scf.RHF(mol).newton(); m.kernel(); m2=scf.RHF(mol); m2.mo_coeff=m.mo_coeff; mc=mcscf.CASCI(m2,mol.nao,4); mc.mo_coeff=m.mo_coeff; mc.fix_spin_(ss=0); X=mc.kernel(m.mo_coeff)[0]; print(d,round((m.e_tot-X)*627.5,1),round((m.e_tot+static(mol,m2,m.mo_coeff,0)[0]-X)*627.5,1),flush=True)
if w=='tw':
    print('ethylene twist cc-pVDZ, eV relative to planar: RHF | HF+static | HF+static+LYP | ref ~3.3 (earlier probe)')
    b=None
    for t in(0,30,60,75,85,90):
        c=np.deg2rad(t); y,z=.9289,1.2321; mol=gto.M(atom=f'C 0 0 .6695; C 0 0 -.6695; H 0 {y} {z}; H 0 {-y} {z}; H {y*np.sin(c)} {y*np.cos(c)} {-z}; H {-y*np.sin(c)} {-y*np.cos(c)} {-z}',basis='cc-pvdz',verbose=0); m=scf.RHF(mol).run(); s_=static(mol,m,m.mo_coeff,2)[0]; l=ec(mol,m.make_rdm1(),',lyp',False); v=np.array([m.e_tot,m.e_tot+s_,m.e_tot+s_+l]); b=v if b is None else b; print(t,((v-b)*27.2114).round(2),flush=True)
