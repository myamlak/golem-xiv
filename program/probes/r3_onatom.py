"""Reference step 3: one closed pair and M equivalent empty orbitals on one atom, coupled only by pair hopping J.
D is the orbital gap; moving the pair costs 2D. Compares the exact energy with the function F of the two-site bond."""
import numpy as np
from scipy.integrate import quad

def b(x): return x*x/np.sqrt(1+x*x) - .5*(np.sqrt(1+x*x)-1)
def f_bond(s): return -4*quad(lambda y: b(.5*s/np.cosh(y)**2), 0, 25)[0]
def mode(j): return 2*quad(lambda w: f_bond(2/(1+w*w)*j), 0, np.inf, limit=200)[0]/(2*np.pi)      # D = 1

for m, hop in ((1, 0.), (3, 0.), (3, .5)):
    print(f'M={m} empty orbitals, pair hopping between them = {hop} J')
    for j in (.05, .1, .2, .3, .5, 1., 3.):
        h = np.full((m+1, m+1), hop*j); h[0, :] = h[:, 0] = j; np.fill_diagonal(h, 2.); h[0, 0] = 0.
        exact = np.linalg.eigvalsh(h)[0]; e = m*mode(j)
        print(f'  J/D {j:4}  exact {exact:9.5f}  F {e:9.5f}  ratio {e/exact:.3f}')
