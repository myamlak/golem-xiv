import sys,time; from bc_requant2 import *; from bc_requant2 import unpack
G={'Be':('Be 0 0 0','def2-tzvpp',3,7.151),
'HNO':('N 0 0 0; O 0 0 1.212; H 1.0081 0 -0.3373','def2-tzvp',2,4.333),
'CH2O':('C 0 0 0; O 0 0 1.208; H 0 0.949 -0.587; H 0 -0.949 -0.587','def2-tzvp',2,10.426),
'ethylene':('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321','def2-svp',1,12.899),
'cyclobutadiene':('C 0.672 0.783 0; C -0.672 0.783 0; C 0.672 -0.783 0; C -0.672 -0.783 0; H 1.434 1.546 0; H -1.434 1.546 0; H 1.434 -1.546 0; H -1.434 -1.546 0','def2-svp',2,4.036),
'glyoxal':('C 0 0.763 0; C 0 -0.763 0; O 1.0325 1.388 0; O -1.0325 -1.388 0; H -0.998 1.234 0; H 0.998 -1.234 0','def2-svp',2,5.502),
'butadiene':('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;H 0 0.106 -2.696; H 0 -1.7 -1.827','def2-svp',2,6.515)}
n,xc=sys.argv[1:3]; at,bas,nst,tbe=G[n]; t=time.time()
nst=int(sys.argv[4]) if len(sys.argv)>4 else nst
E,o=run(at,bas,xc,'auto',nst,nsamp=int(sys.argv[3]) if len(sys.argv)>3 else 800,seed=5,save=f'/tmp/w/cb_{n}_{xc}.npz')
for tag,(r,sp) in o.items():
    e0=sp[0]['e']; print(f"{n} {xc} {tag:8s} TBE(2x) {tbe} | rms {r*Ha:.2f} E0-ESCF {(e0-E)*Ha:+.2f} | "+' '.join(f"{'SxTxQ'[x['mult']-1]}{(x['e']-e0)*Ha:.2f}[{x['w'][2]:.2f}]" for x in sp[1:12]),f'{time.time()-t:.0f}s',flush=True)
