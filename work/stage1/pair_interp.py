"""Interpolation of the task-1 pair table e_pair(s, mu)."""
import csv, numpy as np
from scipy.interpolate import CubicSpline

class PairTable:
    def __init__(self, path='pair_table_shortrange.csv'):
        rows = list(csv.DictReader(open(path)))
        self.s = np.array([float(r['s']) for r in rows])
        order = np.argsort(self.s)
        self.s = self.s[order]
        self.mus = []
        self.cols = {}
        for k in rows[0]:
            if k.startswith('e_pair_mu'):
                mu = float(k.split('mu')[1])
                self.mus.append(mu)
                vals = np.array([float(rows[i][k]) for i in order])
                self.cols[mu] = vals
        self.mus.sort()
        self._spl = {}
        for mu in self.mus:
            v = self.cols[mu]
            self._spl[mu] = CubicSpline(np.log(self.s), v)

    def __call__(self, s, mu):
        s = np.asarray(s, float)
        if mu not in self._spl:
            # nearest exact mu only (table has 0,0.2,...,1)
            raise KeyError(mu)
        sc = np.clip(s, self.s[0], self.s[-1])
        return self._spl[mu](np.log(sc))
