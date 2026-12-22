"""Two-site-referenced static correlation functional: self-consistent prototype.

E[C] = E_HF[C] + E_static[C] + E_dyn[n, Pi]
  E_static : sum over the spin-response eigenvalues of the function F fixed by the exactly solvable two-site model
  E_dyn    : PBE correlation at the spin polarisation implied by the functional's own on-top pair density Pi (optional)
The orbital gradient comes from automatic differentiation; matrix functions use exact divided differences, so
degenerate orbitals are safe. Restricted determinant, real orbitals. Reference implementation: clarity over speed.
"""
import sys, numpy as np, jax, jax.numpy as jnp
from functools import partial
from scipy.special import gammaln, binom
from pyscf import gto, scf, dft, lo
jax.config.update('jax_enable_x64', True)

# ---------------------------------------------------------------- the two-site function F and F'
def _f_table():
    import mpmath as mp
    def f(s):
        z = -mp.mpf(s)**2/4
        return float(-mp.mpf(s)**2/2*mp.hyper([.5, 1, 1, 1.5], [2, .75, 1.25], z))
    x = np.concatenate([[0.], np.geomspace(1e-3, 3e4, 500)])
    return x, np.array([0.]+[f(s) for s in x[1:]])
from scipy.interpolate import CubicSpline
_X, _FV = _f_table()
_LX = np.log(_X[1:]); _G = _FV[1:]/_X[1:]**2*(1+_X[1:]); _SP = CubicSpline(_LX, _G); _K = jnp.array(_SP.c); _LXJ = jnp.array(_LX)
def F(s):
    """F(s) for s >= 0; -s^2/2 for small s, -s for large s."""
    t = jnp.log(jnp.clip(s, 1e-3, 2.9e4)); i = jnp.clip(jnp.searchsorted(_LXJ, t)-1, 0, len(_LX)-2); d = t-_LXJ[i]
    g = ((_K[0, i]*d+_K[1, i])*d+_K[2, i])*d+_K[3, i]
    return jnp.where(s > 1e-3, g*s*s/(1+s), -s*s/2)
Fs = lambda s: jnp.sign(s)*F(jnp.abs(s))

# ---------------------------------------------------------------- symmetric matrix functions with exact derivatives
def _divided(f, w):
    fw = jax.vmap(f)(w); df = jax.vmap(jax.grad(f))(w); dw = w[:, None]-w[None]; near = jnp.abs(dw) < 1e-7*(1+jnp.abs(w[:, None]))
    return fw, jnp.where(near, (df[:, None]+df[None])/2, (fw[:, None]-fw[None])/jnp.where(near, 1., dw))
@partial(jax.custom_vjp, nondiff_argnums=(0,))
def matfun(f, A):
    w, U = jnp.linalg.eigh(A); return (U*jax.vmap(f)(w))@U.T
def _mf(f, A):
    w, U = jnp.linalg.eigh(A); fw, L = _divided(f, w); return (U*fw)@U.T, (U, L)
def _mb(f, res, B):
    U, L = res; B = (B+B.T)/2; return (U@(L*(U.T@B@U))@U.T,)
matfun.defvjp(_mf, _mb)
@jax.custom_vjp
def trF(A):
    return Fs(jnp.linalg.eigvalsh(A)).sum()
def _tf(A):
    w, V = jnp.linalg.eigh(A); return Fs(w).sum(), (w, V)
_dF = jax.vmap(jax.grad(lambda s: F(s)))
def _tb(res, c):
    w, V = res; return (c*(V*_dF(jnp.abs(w)))@V.T,)       # d(sign(w) F(|w|))/dw = F'(|w|)
trF.defvjp(_tf, _tb)
_f1 = jax.grad(lambda s: F(s))
def dtrF(A):
    """V F'(|w|) V^T, the derivative of trF; itself a matrix function, so its own derivative is exact too."""
    return matfun(lambda s: _f1(jnp.abs(s)), A)

_lu = np.linspace(np.log(1e-4), np.log(1e3), 34); _u = np.concatenate([[0.], np.exp(_lu)]); _wu = np.concatenate([[np.exp(_lu[0])], np.exp(_lu)*(_lu[1]-_lu[0])])
_sqrtc = lambda s: jnp.sqrt(jnp.maximum(s, 0.)+1e-14)

class Functional:
    def __init__(self, mol, nc=0, dyn=False, level=1, wmin=2e-3):
        self.mol, self.nc, self.no, self.dyn, self.wmin = mol, nc, mol.nelectron//2, dyn, wmin
        S = mol.intor('int1e_ovlp'); self.S = jnp.array(S); self.h = jnp.array(scf.hf.get_hcore(mol)); self.eri = jnp.array(mol.intor('int2e')); self.enuc = mol.energy_nuc()
        g = dft.gen_grid.Grids(mol); g.level = level; g.build(); self.w = jnp.array(g.weights); ao = dft.numint.eval_ao(mol, g.coords, deriv=1); self.ao = jnp.array(ao)
        e, u = np.linalg.eigh(S); self.Sh = jnp.array((u*np.sqrt(e))@u.T); self.minimal = mol.nao == gto.M(atom=mol.atom, basis='sto-3g', unit=mol.unit, spin=mol.spin, verbose=0).nao
        pm = lo.iao.reference_mol(mol); self.fr = [list(range(a, b)) for _, _, a, b in (mol if self.minimal else pm).aoslice_by_atom()]
        self.S12 = jnp.array(gto.intor_cross('int1e_ovlp', mol, pm)); self.S2 = jnp.array(pm.intor('int1e_ovlp')); self.Si = jnp.array(np.linalg.inv(S))
    def iao(self, Cocc):
        """orthonormal intrinsic atomic orbitals (Knizia 2013) as T = X^T S, shape (n_iao, nao)"""
        if self.minimal: return self.Sh
        S = self.S; P12 = self.Si@self.S12; o = Cocc; ot = P12@jnp.linalg.solve(self.S2, self.S12.T@Cocc); ot = ot@matfun(lambda s: 1/jnp.sqrt(s), ot.T@S@ot)
        a = o@(o.T@S@P12); b = ot@(ot.T@S); A = a@jnp.eye(a.shape[1])*0+o@(o.T@(S@(b@P12))); A = P12+2*A-(o@(o.T@S@P12))-b@P12
        return (A@matfun(lambda s: 1/jnp.sqrt(s), A.T@S@A)).T@S
    def energy(self, C, parts=False):
        """C: orthonormal MOs, occupied first. Invariant to rotations inside the occupied and inside the virtual space."""
        no = self.no; O, V = C[:, :no], C[:, no:]; dm = 2*O@O.T; J = jnp.einsum('pqrs,rs->pq', self.eri, dm); K = jnp.einsum('prqs,rs->pq', self.eri, dm)
        ehf = self.enuc+jnp.sum(dm*(self.h+.5*J-.25*K)); a = self.ao[0]; n = jnp.maximum(jnp.einsum('gp,gp->g', a@dm, a), 1e-14); vx = -(3/jnp.pi*n)**(1/3); Fk = self.h+J+(a.T*(self.w*vx))@a
        Foo, Fvv = O.T@Fk@O, V.T@Fk@V
        Oa = O   # no frozen core is needed: a core orbital sits on one atom, so its sharing weight is zero
        T = self.iao(C[:, :no]); To, Tv = T@Oa, T@V; share = lambda t: 2*sum(s-s@s for s in (t[jnp.array(f)].T@t[jnp.array(f)] for f in self.fr)); Wo, Wv = share(To), share(Tv)   # number fluctuation: 4s(1-s) for a two-centre bond
        n1, n2 = Oa.shape[1], V.shape[1]; g = jnp.einsum('pqrs,pi,qb->ibrs', self.eri, Oa, V); g = jnp.einsum('ibrs,rj,sa->ibja', g, Oa, V)
        so, sv = matfun(_sqrtc, Wo), matfun(_sqrtc, Wv); Kt = jnp.einsum('ki,ibja,lj,ca,bd->kcld', so, g, so, sv, sv).reshape(n1*n2, -1); Kt = (Kt+Kt.T)/2
        # full (non-diagonal) gap matrix, so that its derivative is exact
        Dg = jnp.kron(jnp.eye(n1), Fvv)-jnp.kron(Foo, jnp.eye(n2)); E = 0.; P = 0.
        for u, q in zip(_u, _wu):
            G = matfun(lambda x, u=u: jnp.sqrt(2*jnp.maximum(x, self.wmin)/(jnp.maximum(x, self.wmin)**2+u*u)), Dg); X = G@Kt@G; X = (X+X.T)/2; E = E+q/np.pi*trF(X)
            if self.dyn: P = P+q/np.pi*G@dtrF(X)@G
        ed = 0.
        if self.dyn:
            sw = jnp.kron(so, sv); P = sw@P@sw; f = jnp.einsum('gi,ga->gia', a@Oa, a@V).reshape(len(n), -1); dPi = jnp.einsum('gp,gp->g', f@P, f); dn = 2*jnp.einsum('xgp,gp->xg', self.ao[1:]@dm, a)
            z2 = jnp.clip(-dPi/(n*n/4), 0., 1-1e-10); ed = jnp.sum(jnp.where(n > 1e-9, self.w*n*pbe_c(n, (dn**2).sum(0), z2), 0.))
        return (ehf, E, ed) if parts else ehf+E+ed

# ---------------------------------------------------------------- PBE correlation as a function of zeta^2
def _g2(rs, A, a1, b1, b2, b3, b4):
    s = jnp.sqrt(rs); return -2*A*(1+a1*rs)*jnp.log1p(1/(2*A*(b1*s+b2*rs+b3*rs*s+b4*rs*rs)))
def pbe_c(n, sigma, z2):
    rs = (3/(4*jnp.pi*n))**(1/3); z = jnp.sqrt(z2+1e-24); f = ((1+z)**(4/3)+(1-z)**(4/3)-2)/(2**(4/3)-2); fpp = 1.709920934161365617563962776245
    e0 = _g2(rs, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294); e1 = _g2(rs, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517); ac = -_g2(rs, .0168869, .11125, 10.357, 3.6231, .88026, .49671); z4 = z2*z2
    ec = e0+ac*f/fpp*(1-z4)+(e1-e0)*f*z4; phi = ((1+z)**(2/3)+(1-z)**(2/3))/2; ga = (1-jnp.log(2.))/jnp.pi**2; be = .06672455060314922; kf = (3*jnp.pi**2*n)**(1/3); ks = jnp.sqrt(4*kf/jnp.pi); t2 = sigma/(2*phi*ks*n)**2
    A = be/ga/(jnp.expm1(-ec/(ga*phi**3))+1e-30); y = A*t2; return ec+ga*phi**3*jnp.log1p(be/ga*t2*(1+y)/(1+y+y*y))

# ---------------------------------------------------------------- self-consistency: L-BFGS over occupied-virtual rotations
def orthonormalise(C, S): e, u = np.linalg.eigh(C.T@S@C); return C@(u/np.sqrt(e))@u.T
def minimise(fn, C, S, maxiter=80, gtol=1e-4, verbose=False):
    from scipy.optimize import minimize as mini
    no, n = fn.no, C.shape[1]
    def e(x, C):
        X = x.reshape(no, n-no); A = jnp.block([[jnp.zeros((no, no)), -X], [X.T, jnp.zeros((n-no, n-no))]]); return fn.energy(C@jax.scipy.linalg.expm(A))
    vg = jax.jit(jax.value_and_grad(e)); E = None
    for cyc in range(4):
        r = mini(lambda x: tuple(np.asarray(v, float) for v in vg(jnp.array(x), jnp.array(C))), np.zeros(no*(n-no)), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, gtol=gtol, maxcor=20)); X = r.x.reshape(no, -1)
        from scipy.linalg import expm
        C = orthonormalise(C@expm(np.block([[np.zeros((no, no)), -X], [X.T, np.zeros((n-no, n-no))]])), S)
        if verbose: print('cycle', cyc, r.fun, abs(r.jac).max(), r.nit, flush=True)
        if E is not None and E-r.fun < 1e-6: break
        E = r.fun
    return float(r.fun), C, float(abs(r.jac).max())
def starts(mol):
    """canonical RHF orbitals and natural orbitals of a symmetry-broken UHF: two starting points, no user choice"""
    m = scf.RHF(mol); m.max_cycle = 200; m.kernel(); S = mol.intor('int1e_ovlp'); out = {'rhf': m.mo_coeff}; n = mol.nao; q = np.ones(n)
    for k, (_, _, a, b) in enumerate(mol.aoslice_by_atom()): q[a:b] = 1.6 if k % 2 == 0 else .4
    u = scf.UHF(mol); u.max_cycle = 300; d = np.array(u.get_init_guess(key='atom')); d = np.array([d[0]*np.sqrt(np.outer(q, q)), d[1]*np.sqrt(np.outer(2-q, 2-q))]); u.kernel(d)
    e, v = np.linalg.eigh(S); s = (v*np.sqrt(e))@v.T; w, v = np.linalg.eigh(s@u.make_rdm1().sum(0)@s); out['uno'] = np.linalg.solve(s, v)[:, ::-1]; return m, u, out
