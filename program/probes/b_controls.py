"""Which ingredient matters? Same machinery with other functions F: 'dimer' (exact two-site), 'pade' (same small/large-s limits), 'linear' (-s), 'rpa' (plain transverse RPA, undefined for s>=1)."""
import b_lib as L, b_dimerF_hubbard as Hm, numpy as np
from pyscf import gto,scf,mcscf
base=L.F; Fs={'dimer':base,'pade':lambda s:-.5*s*s/(1+.5*s),'linear':lambda s:-s,'rpa':lambda s:np.where(s<1,np.sqrt(np.clip(1-s,0,None))*0+(np.log1p(-np.minimum(s,.999999))+s),np.nan)}
def E(fn,mol,m,nc,wt=True): L.F=Fs[fn]; return L.static(mol,m,m.mo_coeff,nc,weights=wt)[0]
wat=lambda R:f'O 0 0 0; H {R*np.sin(.912)} 0 {R*np.cos(.912)}; H {-R*np.sin(.912)} 0 {R*np.cos(.912)}'
S=[('N2',lambda R:f'N 0 0 0; N 0 0 {R}',2,[1.1,1.4,1.7,2,2.5,3.5]),('H2O',wat,1,[.96,1.4,1.8,2.4,3.5]),('H8',lambda R:'; '.join(f'H 0 0 {i*R}' for i in range(8)),0,[.8,1.2,1.6,2,3]),('F2',lambda R:f'F 0 0 0; F 0 0 {R}',2,[1.3,1.42,1.7,2]),('H2',lambda R:f'H 0 0 0; H 0 0 {R}',0,[.74,1.2,1.6,2,3])]
print('sto-3g errors vs FCI kcal/mol; columns: dimer | pade | linear | dimer without sharing weights | rpa')
T={k:[] for k in range(5)}
for nm,g,nc,Rs in S:
    dm=None
    for R in Rs:
        mol=gto.M(atom=g(R),basis='sto-3g',verbose=0); m=scf.RHF(mol); m.max_cycle=200; m.kernel(dm); dm=m.make_rdm1(); mc=mcscf.CASCI(m,mol.nao-nc,mol.nelectron-2*nc); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]
        v=[E('dimer',mol,m,nc),E('pade',mol,m,nc),E('linear',mol,m,nc),E('dimer',mol,m,nc,False),E('rpa',mol,m,nc) if nm!='N2' or R<1.2 else np.nan]
        r=[(m.e_tot+t-X)*627.5 for t in v]; [T[k].append(abs(r[k])) for k in range(5)]; print(f'{nm:4s} {R:4.2f} RHF {(m.e_tot-X)*627.5:7.1f} | '+' | '.join(f'{x:8.1f}' for x in r),flush=True)
print('mean abs',[round(float(np.mean(T[k])),1) for k in range(4)],'max',[round(float(np.max(T[k])),1) for k in range(4)],'n',len(T[0]))
