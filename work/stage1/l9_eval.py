import numpy as np, json
from pyscf import gto, scf
from hole_variance import orbital_moments
from pair_interp import PairTable
pt = PairTable()
systems = [('H-', 'H', -1, 'aug-cc-pvqz', -0.527751),
           ('He', 'He', 0, 'aug-cc-pvqz', -2.903724),
           ('Li+', 'Li', 1, 'cc-pvqz', -7.279913),
           ('Be2+', 'Be', 2, 'cc-pvqz', -13.655566),
           ('H2', 'H 0 0 0;H 0 0 .7414', 0, 'aug-cc-pvqz', -1.174476)]
out = {}
for lab, at, q, bas, ex in systems:
    mol = gto.M(atom=at, charge=q, basis=bas, verbose=0)
    m = scf.RHF(mol).run()
    C = m.mo_coeff[:, m.mo_occ > 0]
    dipole, second = orbital_moments(mol, C[:, :1])
    cov = second[:, :, 0, 0] - np.outer(dipole[:, 0, 0], dipole[:, 0, 0])
    eig = np.linalg.eigvalsh(cov)
    s_arith = float(eig.mean())
    s_geom = float(np.exp(np.log(eig).mean()))
    ec_exact = ex - m.e_tot
    for mu in (0.0, 0.4):
        ep = float(pt(np.array([s_arith]), mu)[0])
        if mu == 0.0:
            model = ep; ec0 = ec_exact
            err = 100 * abs(model - ec0) / abs(ec0)
            out[lab] = dict(eig=eig.tolist(), s_arith=s_arith, s_geom=s_geom,
                            E_RHF=float(m.e_tot), Ec_exact=float(ec_exact),
                            e_pair_mu0=model, err_mu0_pct=float(err),
                            e_pair_mu04=float(pt(np.array([s_arith]), 0.4)[0]))
            print(f'{lab:5s} eig {np.round(eig,3)} s {s_arith:.4f} | model {1e3*model:7.2f} exact {1e3*ec_exact:7.2f} mHa err {err:5.1f}%')
json.dump(out, open('l9_results.json', 'w'), indent=1)
