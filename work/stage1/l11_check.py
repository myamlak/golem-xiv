import numpy as np, json
from pyscf import dft
from pair_interp import PairTable
import srxc
pt=PairTable(); out={}
print('Uniform gas: exact full correlation (PW92 libxc) vs candidate2-closure 0.5*N e_pair(s_peak(n),0)')
# Note: candidate2 has N=1 when y=1 (n == n_peak); candidate1 undefined (no finite global density variance)
for rs in (0.5,1.0,2.0,3.0,5.0,10.0,20.0):
    n=3.0/(4*np.pi*rs**3)
    s=(2*np.pi)**-1*(2.0/n)**(2/3)
    rho=np.array([[n/2],[n/2]])
    ec_exact=float(np.ravel(dft.libxc.eval_xc(',pw',rho,spin=1,deriv=0)[0])[0])
    ep=float(pt(np.array([s]),0.0)[0])
    model=0.5*ep
    # reserve at mu=0.4: short-range LDA-like GWS05 ec per particle with s=0 z=0
    _, ec_gws = srxc.sr_pbe_xc(np.array([n]), np.array([0.0]), np.array([0.0]), 0.4)
    res=float(ec_gws[0]/n)
    # short-range LDA correlation from libxc formula e0 - e_lr (the GWS limit)
    # compare reserve to exact unknown; report value
    out[str(rs)]=dict(ec_exact=ec_exact, s_peak=s, e_pair=ep, model_mu0=model,
                      err_model=100*(model/ec_exact-1), reserve_sr_mu04=res)
    print(f'rs {rs:4.1f} s {s:8.4g} exact {1e3*ec_exact:8.2f} model {1e3*model:8.2f} err {100*(model/ec_exact-1):+6.1f}% | srPBE(mu=.4) {1e3*res:8.2f}')
errs=[abs(v['err_model']) for v in out.values()]
print('candidate2-closure mean |err| %',np.mean(errs))
json.dump(out,open('l11_results.json','w'),indent=1)
