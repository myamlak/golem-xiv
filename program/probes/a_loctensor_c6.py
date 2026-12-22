"""C6 from a local gap: chi(r,iu)=n/(w_g^2+4 pi n/3+u^2) (VV form). Gap models:
 VV10: w_g^2 = C |grad n/n|^4, C=0.0093 (fitted by its authors).  LT: w_g = 3n/(2c), c(r)=1/4 int|gamma|^2|r-r'|^2 (no parameter);
 LTt: directional gaps from the tensor c_ab."""
import sys,numpy as np
from pyscf import gto,dft
A=np.arange(6)*np.pi/3; bz='; '.join(f'C {1.3915*np.cos(a)} {1.3915*np.sin(a)} 0; H {2.4715*np.cos(a)} {2.4715*np.sin(a)} 0' for a in A)
M={'He':('He 0 0 0',1.461),'Be':('Be 0 0 0',214),'Ne':('Ne 0 0 0',6.38),'Mg':('Mg 0 0 0',627),'Ar':('Ar 0 0 0',64.3),'Kr':('Kr 0 0 0',129.6),
'H2':('H 0 0 0; H 0 0 .7414',12.1),'N2':('N 0 0 0; N 0 0 1.0977',73.3),'HF':('F 0 0 0; H 0 0 .917',19.0),'H2O':('O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',45.3),
'NH3':('N 0 0 .1; H 0 .9377 -.2816; H .8121 -.4689 -.2816; H -.8121 -.4689 -.2816',89.0),'CH4':('C 0 0 0; H .6276 .6276 .6276; H -.6276 -.6276 .6276; H -.6276 .6276 -.6276; H .6276 -.6276 -.6276',129.7),
'CO':('C 0 0 0; O 0 0 1.128',81.4),'CO2':('C 0 0 0; O 0 0 1.16; O 0 0 -1.16',158.7),'C2H2':('C 0 0 .6015; C 0 0 -.6015; H 0 0 1.663; H 0 0 -1.663',204.1),
'C2H4':('C 0 0 .6695; C 0 0 -.6695; H 0 .9289 1.2321; H 0 -.9289 1.2321; H 0 .9289 -1.2321; H 0 -.9289 -1.2321',300.2),
'C2H6':('C 0 0 .7665; C 0 0 -.7665; H 1.0192 0 1.1629; H -.5096 .8827 1.1629; H -.5096 -.8827 1.1629; H -1.0192 0 -1.1629; H .5096 .8827 -1.1629; H .5096 -.8827 -1.1629',381.8),
'HCl':('Cl 0 0 0; H 0 0 1.2746',130.4),'Cl2':('Cl 0 0 0; Cl 0 0 1.988',389.2),'H2S':('S 0 0 .1; H 0 .9616 -.8269; H 0 -.9616 -.8269',216.8),'CS2':('C 0 0 0; S 0 0 1.553; S 0 0 -1.553',871.1),'C6H6':(bz,1723.)}
x,wx=np.polynomial.legendre.leggauss(16); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in sys.argv[1].split(','):
    at,ref=M[s]; mol=gto.M(atom=at,basis='aug-cc-pvdz' if s=='C6H6' else 'aug-cc-pvtz',verbose=0); m=dft.RKS(mol); m.xc='pbe'; m.grids.level=2; m.kernel()
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([2*2*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=n>1e-9; r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_rr').reshape(9,mol.nao,-1),C,C)
    # c_aa = 1/4*4*sum_ij f_i f_j <i|(r_a-r'_a)^2|j>
    c=np.array([ (n/2)*r[:,a]**2-2*r[:,a]*np.einsum('gi,ij,gj->g',f,d[a],f)+np.einsum('gi,ij,gj->g',f,q[4*a],f) for a in range(3)]); c=np.maximum(c,1e-12); ct=c.sum(0)
    wp=4*np.pi*n/3; a={'VV10':[],'LT':[],'LTt':[],'LT0':[]}
    gv=.0093*((g**2).sum(0)/n**2)**2; gl=(3*n/2/ct)**2; gt=(n/2/c)**2
    for u in np.r_[0,uu]:
        a['VV10'].append((w*n/(gv+wp+u*u)).sum()); a['LT'].append((w*n/(gl+wp+u*u)).sum()); a['LTt'].append((w*n/(gt+wp+u*u)).sum(1).mean() if 0 else sum((w*n/(gt[k]+wp+u*u)).sum() for k in range(3))/3); a['LT0'].append((w*n/(gl+u*u)).sum())
    o={k:3/np.pi*(wu*np.array(v[1:])**2).sum() for k,v in a.items()}
    print(f'{s:5s} ref {ref:8.2f} | '+' | '.join(f'{k} {v:8.2f} {100*(v/ref-1):+5.0f}%' for k,v in o.items())+f' | a0 LT {a["LT"][0]:.2f} VV {a["VV10"][0]:.2f} global gap {3*n@w/(2*ct@w):.3f}',flush=True)
