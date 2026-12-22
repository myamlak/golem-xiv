"""Size consistency of the requantised KS energy: two stretched H2 (R) 20 A apart, 4e4o, versus twice one H2 (2e2o)."""
import sys; from bc_requant import *
xc=sys.argv[1]; R=float(sys.argv[2])
def one(at,nel,k,ns):
    mol=gto.M(atom=at,basis='6-31g**',verbose=0); m=dft.RKS(mol); m.xc=xc; m.grids.level=1; m.kernel(); o=[]
    for be in(0,10,20):
        ec,h,g,r=requant(mol,xc,list(range(k)),nel,m.mo_coeff,nsamp=ns,level=1,wfun=lambda b:np.exp(-.5*be*(b-b.min())),spins=[0,2])
        s=spectrum(ec,h,g,k,nel,6); o.append((s[0]['e'],[ (x['mult'],round((x['e']-s[0]['e'])*Ha,3)) for x in s[1:4]],r*Ha))
    return m.e_tot,o
e1,a=one(f'H 0 0 0; H 0 0 {R}',2,2,300); e2,b=one(f'H 0 0 0; H 0 0 {R}; H 20 0 0; H 20 0 {R}',4,4,1000)
print(f'{xc} R={R} RKS dimer-2mono {(e2-2*e1)*Ha:+.3f} eV | '+' | '.join(f'beta {be}: E {x[0]:.4f}, size error {(y[0]-2*x[0])*Ha:+.3f} eV, rms {y[2]:.2f}' for be,x,y in zip((0,10,20),a,b)),flush=True)
