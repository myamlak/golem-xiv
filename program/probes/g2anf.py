import json,glob,sys,numpy as np
mu=sys.argv[1]; D=[d for f in glob.glob(f'/tmp/w/g2f_{mu}_[0-3].json') for d in json.load(open(f))]
def st(L,l):
    print(f'{l:28s} n={len(L):3d} '+' '.join(f"{q}: {np.mean([d['AE'][q]-d['ref'] for d in L]):+6.1f}/{np.mean([abs(d['AE'][q]-d['ref']) for d in L]):5.1f}/{max(abs(d['AE'][q]-d['ref']) for d in L):5.0f}" for q in('base','old1','flow','flow2')))
print('mean / MAE / max'); st(D,'all'); hv=lambda d:sum(x!='H' for x in d['el'])
for l,c in(('only H,C',lambda d:set(d['el'])<={'H','C'}),('contains F or Cl',lambda d:set(d['el'])&{'F','Cl'}),('contains Si,P,S,Na,Al',lambda d:set(d['el'])&{'Si','P','S','Na','Al'}),('electron poor (Li,Be,B,Al,Na)',lambda d:set(d['el'])&{'Li','Be','B','Al','Na'}),('no H',lambda d:'H' not in d['el'])): st([d for d in D if c(d)],l)
print('per bond (atoms-1): '+' '.join(f"{q} {np.mean([abs(d['AE'][q]-d['ref'])/(len(d['el'])-1) for d in D]):.2f}" for q in('base','old1','flow','flow2')))
# atom-free test: residual after least-squares per-element shifts (reaction energies)
E=sorted({x for d in D for x in d['el']}); A=np.array([[d['el'].count(x) for x in E] for d in D],float)
for q in('base','old1','flow','flow2'):
    y=np.array([d['AE'][q]-d['ref'] for d in D]); s=np.linalg.lstsq(A,y,rcond=None)[0]; r=y-A@s; o=np.argsort(-abs(r))[:7]; print(q,'residual after element shifts: MAE',abs(r).mean().round(2),'| shifts',dict(zip(E,s.round(1))),'| worst',[(D[i]['n'],round(float(r[i]),1)) for i in o])
