import json,glob,sys,numpy as np
mu=sys.argv[1]; R={d['n']:d for p in range(4) for d in json.load(open(f'/tmp/w/g2f_{mu}mggak1.42_{p}.json'))}; B=[d for f in glob.glob(f'/tmp/w/bud_{mu}_?.json') for d in json.load(open(f))]
e=np.array([[R[b['n']]['AE'][q]-R[b['n']]['ref'] for q in('base','flow','flow2')]+[b['os'],b['ss']] for b in (B:=[b for b in B if b['n'] in R])]); n=len(B); s=lambda x:f'{x.mean():+.1f}/{abs(x).mean():.1f}/{abs(x).max():.0f}'
print(n,'mean/MAE/max: base',s(e[:,0]),'| base+lrMP2',s(e[:,0]+e[:,3]+e[:,4]),'| flow+lrMP2',s(e[:,1]+e[:,3]+e[:,4]))
print('missing = a*lrMP2+b:',np.polyfit(e[:,3]+e[:,4],-e[:,0],1).round(2),'corr',np.corrcoef(e[:,3]+e[:,4],-e[:,0])[0,1].round(3))
for b,x in zip(B,e):
    if b['n'] in('H2','N2','CO','H2O','CH4','F2','O3','C2H4','P2','CF4','C6H6','SO2','C2H6','trans-butane'): print(b['n'],x.round(1))
