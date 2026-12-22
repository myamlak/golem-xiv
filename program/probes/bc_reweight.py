import sys,numpy as np; from bc_requant2 import unpack; from bc_requant import spectrum
Ha=27.2114
for f in sys.argv[1:]:
    z=np.load(f); A=z['A']; k,nel=int(z['k']),int(z['nel']); iu=np.triu_indices(k); npq=len(iu[0]); il=np.triu_indices(npq)
    for tag,b in(('scr',z['e']+z['es']),):
        for be in(0,2,5,10,20):
            w=np.exp(-.5*be*(b-b.min())); sol=np.linalg.lstsq(A*w[:,None],b*w,rcond=1e-10)[0]; h,g=unpack(sol,k,iu,il,npq); sp=spectrum(float(z['ecore'])+sol[0],h,g,k,nel,8); e0=sp[0]['e']
            print(f.split('/')[-1],tag,'beta',be,'E0-ESCF %+.2f'%((e0-float(z['esc']))*Ha),'Neff %d'%(w.sum()**2/(w**2).sum()),' '.join(f"{'SxTxQ'[x['mult']-1]}{(x['e']-e0)*Ha:.2f}[{x['w'][2]:.2f}]" for x in sp[1:7]),flush=True)
