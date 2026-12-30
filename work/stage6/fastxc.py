"""Fast NumPy GGA energy densities for the three benchmark functionals.

Matches the libxc functionals used by PySCF (PBE: GGA_X_PBE + GGA_C_PBE; B88:
GGA_X_B88; LYP: GGA_C_LYP; ITYH: GGA_X_ITYH with omega = 0.33; PBE0:
0.75*PBE_x + PBE_c; LC-BLYP: ITYH + LYP) to rounding, evaluated directly from
the published formulas.  Only the energy (deriv = 0) is provided.

Input rho has shape (2, 4, ...): rho[s, 0] = spin density n_s,
rho[s, 1:4] = gradient of n_s.  Returns the XC energy density per volume
(shape (...)), such that E_xc = sum(e_xc * grid_weights).
"""
import numpy as np

# constants (libxc)
PI = np.pi
X_FACTOR_C = 0.9305257363491000250020102180716672510262   # per-spin Dirac coefficient
RS_FACTOR = (3.0/(4.0*PI))**(1.0/3.0)
X2S = 0.5*(6.0*PI**2)**(-1.0/3.0)
KAPPA_PBE = 0.8040
MU_PBE = 0.2195149727645171
BETA_PBE = 0.06672455060314922
GAMMA_PBE = (1.0 - np.log(2.0))/PI**2
B88_BETA = 0.0042
B88_GAMMA = 6.0
LYP_A = 0.04918
LYP_B = 0.132
LYP_C = 0.2533
LYP_D = 0.349
LYP_CF = 0.3*(3.0*PI**2)**(2.0/3.0)
AUX6 = 2.0**(-8.0/3.0)
AUX4 = AUX6/4.0
AUX5 = AUX4/18.0


def _b88_F(x2):
    """B88 enhancement as a function of x^2 = sigma / n^(8/3)."""
    x = np.sqrt(x2)
    return 1.0 + (B88_BETA/X_FACTOR_C)*x2/(1.0 + B88_GAMMA*B88_BETA*x*np.arcsinh(x))


def _pbe_F(x2):
    s2 = X2S**2*x2
    return 1.0 + KAPPA_PBE*MU_PBE*s2/(KAPPA_PBE + MU_PBE*s2)


def _att_erf(a):
    """erf attenuation factor att(a) = 1 - one_minus_attenuation_erf0(a)."""
    a = np.maximum(a, 1e-12)
    x = 1.0/(4.0*a*a)
    from scipy.special import erf
    aux1 = np.sqrt(PI)*erf(1.0/(2.0*a))
    aux2 = np.expm1(-x)
    om = (8.0/3.0)*a*(aux1 + 2.0*a*(aux2 - (2.0*a*a*aux2 + 0.5)))
    return 1.0 - om


def exch_spin(n, sigma, kind, omega=None):
    """Per-spin-channel exchange energy density (n and sigma shapes ...)."""
    npos = np.maximum(n, 1e-30)
    x2 = sigma/npos**(8.0/3.0)
    lda = -X_FACTOR_C*npos**(4.0/3.0)
    if kind == 'pbe':
        return lda*_pbe_F(x2)
    if kind == 'b88':
        return lda*_b88_F(x2)
    if kind == 'ityh':
        F = _b88_F(x2)
        kG = np.sqrt(9.0*PI/(2.0*X_FACTOR_C*F))*npos**(1.0/3.0)
        a = omega/(2.0*kG)
        return lda*F*_att_erf(a)
    raise ValueError(kind)


def pbe_corr(na, nb, gaa, gab, gbb):
    """PBE correlation energy density per volume."""
    na = np.maximum(na, 1e-30)
    nb = np.maximum(nb, 1e-30)
    n = na + nb
    z = np.clip((na - nb)/n, -1.0 + 1e-15, 1.0 - 1e-15)
    rs = RS_FACTOR*n**(-1.0/3.0)
    # PW92
    a = (0.0310907, 0.01554535, 0.0168869)
    al = (0.21370, 0.20548, 0.11125)
    b1 = (7.5957, 14.1189, 10.357)
    b2 = (3.5876, 6.1977, 3.6231)
    b3 = (1.6382, 3.3662, 0.88026)
    b4 = (0.49294, 0.62517, 0.49671)
    sr = np.sqrt(rs)
    gs = []
    for k in range(3):
        gaux = b1[k]*sr + b2[k]*rs + b3[k]*rs*sr + b4[k]*rs*rs
        gs.append(-2.0*a[k]*(1.0 + al[k]*rs)*np.log1p(1.0/(2.0*a[k]*gaux)))
    fz = ((1.0 + z)**(4.0/3.0) + (1.0 - z)**(4.0/3.0) - 2.0)/(2.0**(4.0/3.0) - 2.0)
    fz20 = 1.7099209341613656
    ec_lda = gs[0] + z**4*fz*(gs[1] - gs[0] + gs[2]/fz20) - fz*gs[2]/fz20
    # PBE gradient
    phi = 0.5*((1.0 + z)**(2.0/3.0) + (1.0 - z)**(2.0/3.0))
    xt2 = (gaa + 2.0*gab + gbb)*n**(-8.0/3.0)
    t2 = xt2/(16.0*2.0**(2.0/3.0)*phi**2*rs)
    # E = expm1(-ec_lda/(gamma phi^3)); ratio E/(1+E) = -expm1(ec_lda/(gamma phi^3))
    gphi3 = GAMMA_PBE*phi**3
    ratio = -np.expm1(ec_lda/gphi3)
    E = np.expm1(-ec_lda/gphi3)
    A = BETA_PBE/(GAMMA_PBE*E)
    g = 1.0/(1.0 + A*t2 + A*A*t2*t2)
    ec = gphi3*np.log1p(-g*ratio)
    return n*ec


def lyp_corr(na, nb, gaa, gab, gbb):
    """LYP correlation energy density per volume."""
    na = np.maximum(na, 1e-30)
    nb = np.maximum(nb, 1e-30)
    n = na + nb
    rr = n**(-1.0/3.0)
    z = np.clip((na - nb)/n, -1.0 + 1e-15, 1.0 - 1e-15)
    opz = 1.0 + z
    omz = 1.0 - z
    one_m_z2 = (1.0 - z)*(1.0 + z)
    xt2 = (gaa + 2.0*gab + gbb)*n**(-8.0/3.0)
    xs02 = gaa/na**(8.0/3.0)
    xs12 = gbb/nb**(8.0/3.0)
    opz83 = opz**(8.0/3.0)
    omz83 = omz**(8.0/3.0)
    opz113 = opz**(11.0/3.0)
    omz113 = omz**(11.0/3.0)
    omega = LYP_B*np.exp(-LYP_C*rr)/(1.0 + LYP_D*rr)
    delta = (LYP_C + LYP_D/(1.0 + LYP_D*rr))*rr
    t1 = -one_m_z2/(1.0 + LYP_D*rr)
    t2 = -xt2*one_m_z2*(47.0 - 7.0*delta)/72.0
    t3 = -0.5*LYP_CF*one_m_z2*(opz83 + omz83)
    t4 = AUX4*one_m_z2*(2.5 - delta/18.0)*(xs02*opz83 + xs12*omz83)
    t5 = AUX5*one_m_z2*(delta - 11.0)*(xs02*opz113 + xs12*omz113)
    xt2_cross = xt2 - (xs02*opz83 + xs12*omz83)*AUX6
    t6 = (2.0/3.0)*xt2_cross + AUX6*(opz**2*xs12*omz83 + omz**2*xs02*opz83)/4.0
    return n*LYP_A*(t1 + omega*(t2 + t3 + t4 + t5 + t6))


_CLIB = None
_KIND = {'lc_blyp': 0, 'pbe': 1, 'pbe0': 2, 'blyp': 3}


def backend():
    """'numpy', or the SHA-256 of the optional compiled library when it is used."""
    lib = _clib()
    if not lib:
        return 'numpy'
    import hashlib
    with open(lib._name, 'rb') as stream:
        return 'library ' + hashlib.sha256(stream.read()).hexdigest()


def _clib():
    global _CLIB
    if _CLIB is None:
        import ctypes
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scratch',
                            'fastxc_lib.dll')
        if not os.path.exists(path):
            _CLIB = False
        else:
            lib = ctypes.CDLL(path)
            fn = lib.xc_energy_density
            fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
            fn.restype = None
            _CLIB = lib
    return _CLIB


def xc_energy_density(xc, rho):
    """XC energy density per volume for rho shape (2,4,...)."""
    key = xc.replace('-', '_').lower()
    lib = _clib()
    if lib and key in _KIND and rho.ndim == 3 and rho.shape[:2] == (2, 4):
        r = np.ascontiguousarray(rho, dtype=np.float64)
        out = np.empty(r.shape[2], dtype=np.float64)
        lib.xc_energy_density(_KIND[key], r.ctypes.data, r.shape[2], out.ctypes.data)
        return out
    na, nb = rho[0, 0], rho[1, 0]
    ga = rho[0, 1:4]
    gb = rho[1, 1:4]
    gaa = np.sum(ga*ga, axis=0)
    gbb = np.sum(gb*gb, axis=0)
    gab = np.sum(ga*gb, axis=0)
    if key in ('lc_blyp', 'lcblyp'):
        return (exch_spin(na, gaa, 'ityh', omega=0.33)
                + exch_spin(nb, gbb, 'ityh', omega=0.33)
                + lyp_corr(na, nb, gaa, gab, gbb))
    if key == 'pbe':
        return (exch_spin(na, gaa, 'pbe') + exch_spin(nb, gbb, 'pbe')
                + pbe_corr(na, nb, gaa, gab, gbb))
    if key == 'pbe0':
        return (0.75*(exch_spin(na, gaa, 'pbe') + exch_spin(nb, gbb, 'pbe'))
                + pbe_corr(na, nb, gaa, gab, gbb))
    if key == 'blyp':
        return (exch_spin(na, gaa, 'b88') + exch_spin(nb, gbb, 'b88')
                + lyp_corr(na, nb, gaa, gab, gbb))
    raise ValueError(f'fastxc: unknown functional {xc}')
