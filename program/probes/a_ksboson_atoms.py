"""Fluctuation-field functional, closed-shell atoms. n(r), c(r)=1/4 int|gamma|^2|r-r'|^2 dr' from HF orbitals.
Local frequency omega=3n/(2c) (no parameter). alpha(iu): (a) uncoupled int n/(omega^2+u^2); (b) field coupled by Coulomb,
solved as dielectric sphere problem eps=1+4 pi chi; variants with tensor (radial/tangential) c."""
import sys,numpy as np
from scipy.integrate import solve_ivp
from a_hnc_he import dvr
from pyscf import gto,scf
ref={'He':(1.383,1.461),'Be':(37.76,214),'Ne':(2.669,6.38),'Mg':(71.26,627),'Ar':(11.08,64.3)}
def atom(sym):
    mol=gto.M(atom=sym+' 0 0 0',basis={sym:gto.uncontract(gto.basis.load('cc-pvqz' if sym in('Be','Mg') else 'aug-cc-pvqz',sym))},verbose=0); mf=scf.RHF(mol).run()
    x,wx=np.polynomial.legendre.leggauss(160); rm={'He':10,'Be':22,'Ne':9,'Mg':25,'Ar':14}[sym]; s=(1+x)/2; r=rm*s**2.5; w=wx/2*rm*2.5*s**1.5
    ao=mol.eval_gto('GTOval',np.c_[0*r,0*r,r]); ang=np.array([k[2][-1] for k in mol.ao_labels(fmt=None)]); orbs=[];i=0;no=mol.nelectron//2
    while i<no:
        c=mf.mo_coeff[:,i]
        if sum(c[ang=='s']**2)>.5*sum(c**2): orbs.append((0,(ao@c)*np.sqrt(4*np.pi))); i+=1
        else:
            M=ao@mf.mo_coeff[:,i:i+3]*np.sqrt(4*np.pi/3); k=np.argmax((M**2).sum(1)); R=M@M[k]/np.linalg.norm(M[k]); orbs.append((1,R)); i+=3
    return mol,r,w,orbs
def fields(r,w,orbs):
    n=sum(2*(2*l+1)*R*R for l,R in orbs)/(4*np.pi); x,wx=np.polynomial.legendre.leggauss(8); P={0:1+0*x,1:x}
    g=sum(2*(2*l+1)/(4*np.pi)*np.outer(R,R)[:,:,None]*P[l] for l,R in orbs)**2; rp=r[None,:,None]; r0=r[:,None,None]
    I=lambda f:.25*2*np.pi*np.einsum('ijx,j,x->i',g*f,w*r*r,wx)
    rad=I((r0-rp*x)**2); tan=I(rp**2*(1-x*x)/2)   # <(dz)^2> radial, one tangential component
    return n,rad,tan
u_,wu=np.polynomial.legendre.leggauss(16); uu=.8*(1+u_)/(1-u_); wu=wu*1.6/(1-u_)**2
def dressed(r,w,xr,xt):
    # integral equation for l=1: P=chi(E0+E[P]); solve div(eps grad phi)=0 with phi=f(r)cos, tensor eps, by Riccati in admittance
    from scipy.interpolate import PchipInterpolator as Pc
    er=Pc(r,np.log1p(4*np.pi*xr)); et=Pc(r,np.log1p(4*np.pi*xt)); a=r[0]
    # y = r*eps_r f'/f ; r y' = 2 eps_t - y - y^2/eps_r
    def F(t,y): q=np.exp(t); return 2*np.exp(et(q))-y-y*y/np.exp(er(q))
    e0r,e0t=np.exp(er(a)),np.exp(et(a)); y0=(-e0r+np.sqrt(e0r**2+8*e0r*e0t))/2
    y=solve_ivp(F,(np.log(a),np.log(r[-1])),[y0],method='LSODA',rtol=1e-9,atol=1e-10).y[0,-1]; return r[-1]**3*(y-1)/(y+2)
if __name__=='__main__':
    for s in ref:
        mol,r,w,orbs=atom(s); n,rad,tan=fields(r,w,orbs); c=rad+2*tan; W=4*np.pi*w*r*r; out=[]
        for tag,(or_,ot) in {'iso':(3*n/(2*c),)*2,'tensor':(n/(2*rad),n/(2*tan))}.items():
            for lab in('bare','dressed'):
                a=[]
                for u in np.r_[0,uu]:
                    xr,xt=n/(or_**2+u*u),n/(ot**2+u*u); a.append((W*(xr+2*xt)/3).sum() if lab=='bare' else dressed(r,w,xr,xt))
                a=np.array(a); out.append(f'{tag}/{lab}: a {a[0]:.2f} C6 {3/np.pi*(wu*a[1:]**2).sum():.2f}')
        # global Unsold: one frequency
        O=3*(W*n).sum()/(2*(W*c).sum()); print(s,'ref',ref[s],f'N {(W*n).sum():.3f} | single-frequency a {(W*n).sum()/O**2:.2f} |',' | '.join(out),flush=True)
