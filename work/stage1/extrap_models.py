"""Angular-momentum extrapolation models for Gaussian-shell well series."""
import numpy as np


def ref_l3l4(E3, E4):
    return E4 + (E4 - E3) * 27.0 / 37.0


def two_point(E3, E4, p):
    return E4 + (E4 - E3) * 3.0 ** p / (4.0 ** p - 3.0 ** p)


def three_point(E2, E3, E4, p1, p2):
    A = np.array([[1.0, 2.0 ** (-p1), 2.0 ** (-p2)],
                  [1.0, 3.0 ** (-p1), 3.0 ** (-p2)],
                  [1.0, 4.0 ** (-p1), 4.0 ** (-p2)]])
    return np.linalg.solve(A, np.array([E2, E3, E4]))[0]


def geometric(E2, E3, E4):
    r = (E4 - E3) / (E3 - E2)
    return E4 + (E4 - E3) * r / (1.0 - r)


def exp_sqrt(E2, E3, E4):
    # E = Einf + a exp(-b sqrt(L))? fit numerically not here
    pass
