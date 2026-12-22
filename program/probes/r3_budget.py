"""Energy budget: how much long-range (erf(mu r)/r) second-order correlation is missing in the base?  Molecules of G2/97 and atoms, HF orbitals and HF gaps, frozen core. usage: part nparts maxheavy"""
import sys,os,json,time; part,npart,maxh=map(int,sys.argv[1:4]); os.environ.setdefault('MU','0.4'); os.environ['BASE']='mgga'; keep=sys.argv[:]; sys.argv=['x','0','0',str(maxh)]
exec(open('/mnt/project-files/dft-tddft/probes/r3_g2.py').read().split("if __name__=='__main__'")[0])
part,npart,maxh=map(int,keep[1:4])
def L3(mol,mu):
    aux=df.make_auxmol(mol,'def2-universal-jkfit')
    with mol.with_range_coulomb(mu),aux.with_range_coulomb(mu): I=df.incore.aux_e2(mol,aux,'int3c2e',aosym='s1'); M2=aux.intor('int2c2e')
    x,U=np.linalg.eigh(M2); q=x>1e-8*x[-1]; return (I.reshape(-1,len(x))@(U[:,q]/np.sqrt(x[q]))).reshape(mol.nao,mol.nao,-1)
nc=lambda z:0 if z<3 else 1 if z<11 else 5
def mp2(mol,m,spin):
    I=L3(mol,MU); C=m.mo_coeff if spin else np.array([m.mo_coeff]*2); e=m.mo_energy if spin else np.array([m.mo_energy]*2); n=mol.nelec; k=sum(nc(z) for z in mol.atom_charges()); B=[];D=[]
    for s in(0,1): O,V=C[s][:,k:n[s]],C[s][:,n[s]:]; B.append(np.einsum('mnP,mi,na->iaP',I,O,V,optimize=True)); D.append(e[s][n[s]:][None]-e[s][k:n[s]][:,None])
    os_=ss=0.
    for s,t in((0,1),(0,0),(1,1)):
        if s==1 and not spin: break
        for i in range(B[s].shape[0]):
            if 0 in B[s].shape or 0 in B[t].shape: continue
            g=np.einsum('aP,jbP->ajb',B[s][i],B[t],optimize=True); d=D[s][i][:,None,None]+D[t][None]
            if s!=t: os_-=(g*g/d).sum()
            else: x=np.einsum('aP,jbP->ajb',B[s][i],B[t],optimize=True).transpose(2,1,0); ss-=.5*(g*(g-x)/d).sum()
    return os_,(ss if spin else 2*ss)
if __name__=='__main__':
    fn=f'/tmp/w/bud_at_{MU}.json'
    if os.path.exists(fn): A=json.load(open(fn))
    else:
        A={}
        for z,s in Z.items(): mol=gto.M(atom=z,basis=BAS,spin=s,verbose=0); m=scf.UHF(mol).newton(); m.kernel(); A[z]=mp2(mol,m,1)
        json.dump(A,open(fn,'w'))
    if npart==0: print({k:(round(v[0]*627.5,1),round(v[1]*627.5,1)) for k,v in A.items()}); sys.exit()
    ref_={d['n']:d for p in range(4) for d in json.load(open(f'/tmp/w/g2f_{MU}mgga_{p}.json'))}; out=[]
    L=sorted(ref_,key=lambda n:len(ref_[n]['el'])+3*sum(x!='H' for x in ref_[n]['el']))[part::npart]; t0=time.time()
    for n in L:
        el=ref_[n]['el']
        if sum(x!='H' for x in el)>maxh: continue
        mol=gto.M(atom=[(a,p) for a,p in zip(el,data[n]['positions'])],basis=BAS,verbose=0); m=scf.RHF(mol).density_fit(); m.kernel(); e=mp2(mol,m,0); at=np.sum([A[x] for x in el],0); d=(at-np.array(e))*627.5095; out.append(dict(n=n,os=float(d[0]),ss=float(d[1]))); json.dump(out,open(f'/tmp/w/bud_{MU}_{part}.json','w'))
        if time.time()-t0>95: break
