"""Short-range PBE exchange and Goll-Werner-Stoll short-range PBE correlation
(adapted from program/probes/r3_srgga.py, with the PySCF libxc DLL path)."""
import ctypes, os
import numpy as np
import pyscf.lib
from pyscf import dft

def _libxc_path():
    """The LibXC library bundled with PySCF, on Windows, Linux and macOS."""
    here = os.path.dirname(pyscf.lib.__file__)
    for sub in ('', os.path.join('deps', 'lib'), os.path.join('deps', 'bin')):
        for name in ('libxc.dll', 'libxc.so', 'libxc.dylib', 'xc.dll'):
            path = os.path.join(here, sub, name)
            if os.path.exists(path):
                return path
    raise ImportError('no LibXC library found below ' + here)


_L = ctypes.CDLL(_libxc_path())
_L.xc_func_alloc.restype = ctypes.c_void_p
_D = ctypes.POINTER(ctypes.c_double)


def sr_lda_exc(n, mu):
    """Short-range LDA exchange energy per particle, LibXC 546 (erfc interaction), unpolarised."""
    p = ctypes.c_void_p(_L.xc_func_alloc())
    assert _L.xc_func_init(p, 546, 1) == 0
    _L.xc_func_set_ext_params(p, (ctypes.c_double * 1)(mu))
    n = np.ascontiguousarray(np.maximum(n, 1e-14))
    out = np.zeros_like(n)
    _L.xc_lda_exc(p, ctypes.c_size_t(len(n)), n.ctypes.data_as(_D), out.ctypes.data_as(_D))
    _L.xc_func_end(p)
    return out


def lr_pw_correlation_exc(n, mu):
    """Long-range part of PW92 correlation (LibXC 590), unpolarised, energy per particle."""
    p = ctypes.c_void_p(_L.xc_func_alloc())
    assert _L.xc_func_init(p, 590, 1) == 0
    _L.xc_func_set_ext_params(p, (ctypes.c_double * 1)(mu))
    n = np.ascontiguousarray(np.maximum(n, 1e-14))
    out = np.zeros_like(n)
    _L.xc_lda_exc(p, ctypes.c_size_t(len(n)), n.ctypes.data_as(_D), out.ctypes.data_as(_D))
    _L.xc_func_end(p)
    return out


def lr_pw_correlation_exc_pol(n, z, mu):
    """Long-range PW92 correlation energy per particle, spin-polarised (LibXC 590)."""
    p = ctypes.c_void_p(_L.xc_func_alloc())
    assert _L.xc_func_init(p, 590, 2) == 0
    _L.xc_func_set_ext_params(p, (ctypes.c_double * 1)(mu))
    n = np.ascontiguousarray(np.maximum(n, 1e-14))
    a = np.maximum(n * (1 + z) / 2.0, 1e-14)
    b = np.maximum(n * (1 - z) / 2.0, 1e-14)
    rho = np.ascontiguousarray(np.stack([a, b], axis=1))
    out = np.zeros_like(n)
    _L.xc_lda_exc(p, ctypes.c_size_t(len(n)), rho.ctypes.data_as(_D), out.ctypes.data_as(_D))
    _L.xc_func_end(p)
    return out


def srx_pbe(n, s, mu):
    """Short-range PBE exchange energy per particle (unpolarised); n density, s=|grad n|^2."""
    p = ctypes.c_void_p(_L.xc_func_alloc())
    assert _L.xc_func_init(p, 524, 1) == 0
    _L.xc_func_set_ext_params(p, (ctypes.c_double * 1)(mu))
    n = np.ascontiguousarray(np.maximum(n, 1e-13))
    s = np.ascontiguousarray(s)
    out = np.zeros_like(n)
    _L.xc_gga_exc(p, ctypes.c_size_t(len(n)), n.ctypes.data_as(_D), s.ctypes.data_as(_D),
                  out.ctypes.data_as(_D))
    _L.xc_func_end(p)
    return out


def sr_pbe_xc(n, s, z, mu, one_electron_free=False):
    """Short-range PBE exchange and GWS05 short-range correlation energy densities.

    Returns (ex_density, ec_density).  z is the spin polarisation (unused for the
    exchange which is evaluated unpolarised, as in r3_srgga.exc).
    If one_electron_free is True the same-spin correlation parts are multiplied by
    1 - tau_W/tau supplied through the optional extra argument?  Here the
    one-electron-free correction needs tau; see sr_pbe_ec1.
    """
    a = 0.5 * (1 + z)
    b = 0.5 * (1 - z)
    ex = n * a * srx_pbe(2 * a * n, 4 * a * a * s, mu) \
         + n * b * srx_pbe(np.maximum(2 * b * n, 1e-13), 4 * b * b * s, mu)
    # GWS05: PBE H with eps_c -> short-range LDA and beta -> beta*(eps_sr/eps_full)^2.78
    n0 = np.maximum(n, 1e-13)
    e0 = dft.libxc.eval_xc(',pw', (n0 * a, n0 * b), spin=1, deriv=0)[0]
    # short-range LDA correlation: full PW92 minus long-range part
    e_lr = lr_pw_correlation_exc_pol(n0, z, mu)
    es = np.minimum(e0 - e_lr, -1e-14)
    q = np.clip(es / np.minimum(e0, -1e-14), 0, 1)
    beta = 0.06672455060314922 * q ** 2.78
    ga = (1.0 - np.log(2.0)) / np.pi ** 2
    ph = ((1 + z) ** (2 / 3) + (1 - z) ** (2 / 3)) / 2
    kf = (3 * np.pi ** 2 * n0) ** (1 / 3)
    ks = np.sqrt(4 * kf / np.pi)
    t2 = s / (2 * ph * ks * n0) ** 2
    A = beta / ga / (np.expm1(np.minimum(-es / (ga * ph ** 3), 500)) + 1e-30)
    y = A * t2
    h = ga * ph ** 3 * np.log1p(beta / ga * t2 * (1 + y) / (1 + y + y * y))
    ec = n * (es + h)
    return ex, ec
