"""SMEARED: every fluctuation is a Gaussian of variance s(r)=c(r)/n(r), its own zero-point spread (w=1/(2s)).
Interaction energies with NO parameter and NO virtual orbitals: exact exchange (PBE orbitals) + field correlation energy
E_c = 1/(2 pi) int du Tr[ln(1+K^-1 M(iu)) - K^-1 M(iu)], M=int grad P . chi(iu) . grad Q, chi from the hole-averaged tensor gap. Counterpoise corrected."""
import sys,numpy as np
from pyscf import gto,dft,scf
x,wx=np.polynomial.legendre.leggauss(10); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2; H=627.5095; ENV=__import__('os').environ; SM=float(__import__('os').environ.get('SM','1')); AX=float(__import__('os').environ.get('AX','2.6')); AN=int(__import__('os').environ.get('AN','0'))
def smooth(am,r,s2):
    """gradient of every aux primitive convolved with a Gaussian of variance s2(r) per direction (order as pyscf spherical s,p,d)"""
    out=[]
    for i in range(am.nbas):
        l=am.bas_angular(i); a=am.bas_exp(i)[0]; d=(r-am.bas_coord(i)).T; q=1+2*a*s2; al=a/q; N=gto.gto_norm(l,a); x,y,z=d; o=np.zeros_like(x); e=np.ones_like(x)
        if l==0: S=[e]; G=[(o,o,o)]; N*=np.sqrt(1/4/np.pi)
        elif l==1: S=[x,y,z]; G=[(e,o,o),(o,e,o),(o,o,e)]; N*=np.sqrt(3/4/np.pi)
        else:
            c1=np.sqrt(15/4/np.pi); c2=np.sqrt(5/16/np.pi)
            S=[c1*x*y,c1*y*z,c2*(2*z*z-x*x-y*y),c1*x*z,c1/2*(x*x-y*y)]; G=[(c1*y,c1*x,o),(o,c1*z,c1*y),(-2*c2*x,-2*c2*y,4*c2*z),(c1*z,o,c1*x),(c1*x,-c1*y,o)]
        R=N*q**(-(l+1.5))*np.exp(-al*(d*d).sum(0))
        for Sk,Gk in zip(S,G): out.append([R*(Gk[k]-2*al*d[k]*Sk) for k in range(3)])
    return np.array(out).transpose(1,2,0)
def energy(at0,basis):
    geo=[('X-'+a if gh else a,p) for a,p,gh in at0]
    mol=gto.M(atom=geo,basis=basis,verbose=0); m=dft.RKS(mol) if mol.natm<3 else dft.RKS(mol).density_fit(); m.xc=ENV.get('XC','pbe'); m.grids.level=2; m.grids.prune=None; m.grids.atom_grid=tuple(map(int,ENV.get('GR','40,194').split(','))); m.conv_tol=1e-9; epbe=m.kernel()
    hf=scf.RHF(mol) if mol.natm<3 else scf.RHF(mol).density_fit(); exx=hf.energy_tot(dm=m.make_rdm1())
    r,w=m.grids.coords,m.grids.weights; C=m.mo_coeff[:,m.mo_occ>0]; ao=m._numint.eval_ao(mol,r,deriv=1); f=ao[0]@C; g=np.array([4*(f*(ao[k]@C)).sum(1) for k in(1,2,3)]); n=2*(f*f).sum(1); K=(n>1e-8)&(w>1e-12); r,w,f,g,n=r[K],w[K],f[K],g[:,K],n[K]; del ao
    d=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_r'),C,C); q=np.einsum('xpq,pi,qj->xij',mol.intor('int1e_rr').reshape(9,mol.nao,-1),C,C)
    D=np.array([((f@d[a])*f).sum(1) for a in range(3)]); c=np.zeros((len(n),3,3))
    for a in range(3):
        for b in range(3): c[:,a,b]=(n/2)*r[:,a]*r[:,b]-r[:,a]*D[b]-r[:,b]*D[a]+((f@q[3*a+b])*f).sum(1)
    ip=lambda F: (f*(w*F)[:,None]).T@f
    c0=c.copy(); one=ip(np.ones(len(n)))
    for a in range(3):
        for b in range(3): c[:,a,b]=c0[:,a,b] if ENV.get('NOAVG') else 2*((f@ip(c0[:,a,b]/n))*f).sum(1)
    chk=(abs(np.einsum('g,gab->ab',w,c-c0)).max(), abs(one-np.eye(len(one))).max())
    ev,V=np.linalg.eigh(c); ev=np.maximum(ev,1e-12); gt=(n[:,None]/2/ev)**2; gs=(1.5*n/ev.sum(1))**2; wp=4*np.pi*n/3
    ex=lambda z,l:[.04*(.5 if AN else 1)*AX**k for k in range(AN+{0:(6 if z<3 else 9),1:(5 if z<3 else 8),2:(3 if z<3 else 5)}[l])] 
    am=gto.M(atom=geo,basis={a:[[l,[e,1.]] for l in(0,1,2) for e in ex(gto.charge(a.replace('X-','')),l)] for a in set(q[0] for q in geo)},verbose=0)
    T=2*am.intor('int1e_kin'); e,U=np.linalg.eigh(am.intor('int1e_ovlp')); U=U[:,e>1e-7]/np.sqrt(e[e>1e-7]); 
    if ENV.get('GAP')=='VV':   # control: VV10 gap, isotropic, width 1/(2w)
        wv=np.sqrt(.0093)*(g**2).sum(0)/n**2; wv=np.maximum(wv,1e-3); ev=np.repeat((n/2/wv)[:,None],3,1); gt=(n[:,None]/2/ev)**2
    s2=(ev/n[:,None]).mean(1); dP=smooth(am,r,SM*s2)@U; T=U.T@T@U
    E=0; iso=[]
    for u,wq in zip(uu,wu):
        X=1/(gt+u*u); S=np.zeros_like(T)
        for a in range(3):
            Y=sum(((w*n)*(X*V[:,a]*V[:,b]).sum(1))[:,None]*dP[b] for b in range(3)); S+=dP[a].T@Y
        L=np.linalg.cholesky(T/(4*np.pi)); Z=np.linalg.solve(L,np.linalg.solve(L,S).T); z=np.linalg.eigvalsh((Z+Z.T)/2); E+=wq/(2*np.pi)*(np.log1p(z)-z).sum(); vv=np.array([sum(((w*n)*(X*V[:,a]*V[:,b]).sum(1))@dP[b] for b in range(3)) for a in range(3)]); iso.append(((w*n)[:,None]*X).sum()/3-np.trace(vv@np.linalg.solve(T/(4*np.pi)+S,vv.T))/3)
    return epbe,exx,E,len(n),len(T),3/np.pi*(wu*np.array(iso)**2).sum()
P0='/mnt/project-files/dft-tddft/probes/'
if __name__=='__main__':
    s,basis=sys.argv[1:3]
    MM=__import__('json').load(open(P0+'mols.json'))
    if s=='check':
        am=gto.M(atom='O 0 .1 .2; H .3 0 1',basis={k:[[l,[e,1.]] for l in(0,1,2) for e in(.3,2.)] for k in('O','H')},spin=None,verbose=0); r=np.random.rand(50,3); print('smooth(0) vs pyscf',abs(smooth(am,r,np.zeros(50))-dft.numint.eval_ao(am,r,deriv=1)[1:]).max()); sys.exit()
    if ',' in s or s in MM:
        for k in s.split(','):
            q=energy([(p.split()[0],tuple(map(float,p.split()[1:])),0) for p in MM[k][0].split(';')],basis); rf=MM[k][1]; print(f'{k:5s} C6 {q[5]:8.2f} ref {rf:8.2f} {100*(q[5]/rf-1):+4.0f}%  Ec field {q[2]:.4f}',flush=True)
        sys.exit()
    from ase.data.s22 import create_s22_system,data
    if s=='Ar2': pos=np.array([[0,0,0],[0,0,float(ENV.get('RR','3.76'))]]); Z=['Ar','Ar']; na=1; ref=-.285
    else: A=create_s22_system(s); pos=A.positions; Z=A.get_chemical_symbols(); na=data[s]['dimer atoms'][0]; ref=data[s]['interaction energy CC']*23.0605
    mk=lambda real:[(Z[i],tuple(pos[i]),i not in real) for i in range(len(Z))]
    from concurrent.futures import ProcessPoolExecutor
    N=len(Z)
    r=[energy(mk(R),basis) for R in(range(N),range(na),range(na,N))]
    d=[(r[0][k]-r[1][k]-r[2][k])*H for k in range(3)]
    print(f'{s:22s} ref {ref:7.2f} | PBE {d[0]:7.2f} | EXX {d[1]:8.3f} field {d[2]:9.4f} total {d[1]+d[2]:8.3f} | ng {r[0][3]} naux {r[0][4]}',flush=True)
