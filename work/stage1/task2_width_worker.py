"""Compute selected widths for a saved Nmax matrix (for parallel continuation)."""
import sys, json, time
import numpy as np
from scipy.sparse import load_npz
from fci4 import FCI4
from task2_worker import WIDTHS, classify, hf_references
from hf_well import integrals

Nmax = int(sys.argv[1]); idxs = [int(x) for x in sys.argv[2].split(',')]
H2 = load_npz(f'fci4_N{Nmax}_H2.npz'); h1d = np.load(f'fci4_N{Nmax}_h1.npy')
f = FCI4(Nmax, eri_kwargs=dict(nr=160, mq=70))
f._matrices = (h1d, H2)
b, eri = integrals(Nmax, 2, nr=160, mq=70)
real_cache = {Nmax: (b, eri)}
for iw in idxs:
    w = float(WIDTHS[iw]); t1 = time.time()
    vals, vecs = f.diagonalize(w, k=4)
    cl = classify(f, vals, vecs)
    refs = hf_references(Nmax, w, real_cache)
    row = dict(Nmax=Nmax, w=w, E_3P=cl.get('3P'), E_1D=cl.get('1D'), E_1S=cl.get('1S'),
               states=cl['all'], **refs)
    json.dump(row, open(f'task2_N{Nmax}_w{iw}.json', 'w'), indent=1)
    print(f'Nmax {Nmax} iw {iw} w {w:.4f}: 1D {cl.get("1D"):.6f} t {time.time()-t1:.1f}s', flush=True)
