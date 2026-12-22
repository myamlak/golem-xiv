"""Template for a new candidate:  python3 laws.py --candidate example_candidate.py:filling_scaled"""
from laws import trace, f_odd

def filling_scaled(model):
    """bare spin channel, scaled by the filling of the whole molecule: passes the bonding laws of uniform lattices, but not size consistency"""
    nu = model.nel/2/len(model.h)
    return trace(model, 4*nu*(1-nu)*model.exchange, f_odd)
