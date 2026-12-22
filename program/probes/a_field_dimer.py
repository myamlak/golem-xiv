"""Interaction energies with NO parameter and NO virtual orbitals: exact exchange (PBE orbitals) + field correlation energy
E_c = 1/(2 pi) int du Tr[ln(1+K^-1 M(iu)) - K^-1 M(iu)], M=int grad P . chi(iu) . grad Q, chi from the hole-averaged tensor gap. Counterpoise corrected."""
import sys,numpy as np
from pyscf import gto,dft,scf
x,wx=np.polynomial.legendre.leggauss(10); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2; H=627.5095
def energy(at0,basis):
    geo=[('X-'+a if gh else a,p) for a,p,gh in at0]
    mol=gto.M(atom=geo,basis=basis,verbose=0); m=dft.RKS(mol).density_fit(); m.xc='pbe'; m.grids.level=2; m.grids.prune=None; m.grids.atom_grid=(40,194); m.conv_tol=1e-9; epbe=m.kernel()
    hf=scf.RHF(mol).density_fit(); exx=hf.energy_tot(dm=m.make_rdm1())
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=(n>1e-8)&(w>1e-12); r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]; del ao
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_rr').reshape(9,mol.nao,-1),C,C)
    D=np.array([((f@d[a])*f).sum(1) for a in range(3)]); c=np.zeros((len(n),3,3))
    for a in range(3):
        for b in range(3): c[:,a,b]=(n/2)*r[:,a]*r[:,b]-r[:,a]*D[b]-r[:,b]*D[a]+((f@q[3*a+b])*f).sum(1)
    ip=lambda F: (f*(w*F)[:,None]).T@f
    c0=c.copy(); one=ip(np.ones(len(n)))
    for a in range(3):
        for b in range(3): c[:,a,b]=2*((f@ip(c0[:,a,b]/n))*f).sum(1)
    chk=(abs(np.einsum('g,gab->ab',w,c-c0)).max(), abs(one-np.eye(len(one))).max())
    ev,V=np.linalg.eigh(c); ev=np.maximum(ev,1e-12); gt=(n[:,None]/2/ev)**2; gs=(1.5*n/ev.sum(1))**2; wp=4*np.pi*n/3
    ex=lambda z,l:[.04*2.6**k for k in range({0:(6 if z<3 else 9),1:(5 if z<3 else 8),2:(3 if z<3 else 5)}[l])] 
    am=gto.M(atom=geo,basis={a:[[l,[e,1.]] for l in(0,1,2) for e in ex(gto.charge(a.replace('X-','')),l)] for a in set(q[0] for q in geo)},verbose=0)
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-7]/np.sqrt(e[e>1e-7]); dP=np.array([a@U for a in dft.numint.eval_ao(am,r,deriv=1)[1:]]); T=U.T@T@U
    E=0; El=0
    for u,wq in zip(uu,wu):
        X=1/(gt+u*u); S=np.zeros_like(T)
        for a in range(3):
            Y=sum(((w*n)*(X*V[:,a]*V[:,b]).sum(1))[:,None]*dP[b] for b in range(3)); S+=dP[a].T@Y
        L=np.linalg.cholesky(T/(4*np.pi)); Z=np.linalg.solve(L,np.linalg.solve(L,S).T); z=np.linalg.eigvalsh((Z+Z.T)/2); E+=wq/(2*np.pi)*(np.log1p(z)-z).sum()
    return epbe,exx,E,len(n),len(T)
if __name__=='__main__':
    s,basis=sys.argv[1:3]
    if s in('He','Ne','Ar','H2'): 
        at={'He':[('He',(0,0,0),0)],'Ne':[('Ne',(0,0,0),0)],'Ar':[('Ar',(0,0,0),0)],'H2':[('H',(0,0,0),0),('H',(0,0,.7414),0)]}[s]; print(s,'Ec field',round(energy(at,basis)[2],4),flush=True); sys.exit()
    from ase.data.s22 import create_s22_system,data
    if s=='Ar2': pos=np.array([[0,0,0],[0,0,3.76]]); Z=['Ar','Ar']; na=1; ref=-.285
    else: A=create_s22_system(s); pos=A.positions; Z=A.get_chemical_symbols(); na=data[s]['dimer atoms'][0]; ref=data[s]['interaction energy CC']*23.0605
    mk=lambda real:[(Z[i],tuple(pos[i]),i not in real) for i in range(len(Z))]
    from concurrent.futures import ProcessPoolExecutor
    N=len(Z)
    r=[energy(mk(R),basis) for R in(range(N),range(na),range(na,N))]
    d=[(r[0][k]-r[1][k]-r[2][k])*H for k in range(3)]
    print(f'{s:22s} ref {ref:7.2f} | PBE {d[0]:7.2f} | EXX {d[1]:7.2f} field {d[2]:7.2f} total {d[1]+d[2]:7.2f} | ng {r[0][3]} naux {r[0][4]}',flush=True)
