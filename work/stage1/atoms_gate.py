import numpy as np, json
from atoms_probe import atom_data
from candidates import N_one, N_local_density, TwoPairTable
from pair_interp import PairTable
pt=PairTable(); tp=TwoPairTable()
exact=dict(He=42.0,Be=94.3,Ne=390.5,Mg=438.3,Ar=722.2)
out={}
print('Atoms He-Ar, mu=0 full interaction correlation energy (mHa)')
for sym in ('He','Be','Ne','Mg','Ar'):
    d=atom_data(sym); n,w,s=d['n'],d['w'],d['sscalar']; V=d['V']
    ep=pt(s,0.0); ww=w*0.5*n*ep
    vals={}
    vals['N1']=float(np.sum(ww))
    vals['cand1']=float(np.sum(ww*tp(n,s,V)))
    vals['cand2']=float(np.sum(ww*N_local_density(n,s,V)))
    out[sym]=dict(exact=exact[sym], **{k:-1000*v for k,v in vals.items()})
    print(f"{sym}: exact {exact[sym]:6.1f} | N1 {-1000*vals['N1']:7.2f} ({100*(vals['N1']/ (-exact[sym]/1000)-1):+5.1f}%) | cand1 {-1000*vals['cand1']:7.2f} ({100*(vals['cand1']/(-exact[sym]/1000)-1):+5.1f}%) | cand2 {-1000*vals['cand2']:7.2f} ({100*(vals['cand2']/(-exact[sym]/1000)-1):+5.1f}%)")
for k in ('N1','cand1','cand2'):
    errs=[abs(out[s][k]/exact[s]-1) for s in exact]
    print(k,'mean abs error %',100*np.mean(errs),'max',100*max(errs))
json.dump(out,open('atoms_gate.json','w'),indent=1)
