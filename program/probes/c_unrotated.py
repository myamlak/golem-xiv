"""What do rotated determinants add over LFDFT-type sampling? Keep only elements that energies of unrotated
occupation-number determinants can fix: h_pp, (pp|qq), (pq|pq); all others set to zero (no symmetry model available)."""
import sys,numpy as np; from bc_requant2 import unpack; from bc_requant import spectrum
for f in sys.argv[1:]:
    z=np.load(f); k,nel=int(z['k']),int(z['nel']); iu=np.triu_indices(k); n=len(iu[0]); il=np.triu_indices(n)
    s=np.linalg.lstsq(z['A'],z['e']+z['es'],rcond=1e-10)[0]; h,g=unpack(s,k,iu,il,n); I=np.eye(k); mask=np.einsum('pq,rs->pqrs',I,I)+np.einsum('pr,qs->pqrs',I,I)+np.einsum('ps,qr->pqrs',I,I)>0
    for t,H,Gm in(('rotated (full)',h,g),('unrotated only',h*I,g*mask)):
        sp=spectrum(float(z['ecore'])+s[0],H,Gm,k,nel,14); e0=sp[0]['e']; print(f.split('/')[-1],t,' '.join(f"{'SxTxQxx'[x['mult']-1]}{(x['e']-e0)*27.2114:.2f}[{x['w'][2]:.2f}]" for x in sp[1:9]),flush=True)
