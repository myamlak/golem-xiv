"""Broad test: every closed-shell molecule of the G2/97 set (geometries, enthalpies from ase), one fixed definition, no choice per molecule.
range parameter from the hydrogen atom (MU=0.57).  usage: r3_g2.py part nparts maxheavy ; prints one line per molecule and saves json"""
import sys,os,json,time; part,npart,maxh=map(int,sys.argv[1:4]); names=sys.argv[4].split(',') if len(sys.argv)>4 else None; MU=float(os.environ.get('MU','0.57')); os.environ['MU']=str(MU); sys.argv=['x','none','0']
P0='/mnt/project-files/dft-tddft/probes/'; sys.path.insert(0,P0); import numpy as np
from r3_twochannel import f2,Fodd,UF,WF; import b4_rsh as R; from b4_rsh import G,sr_exc; from pyscf import gto,scf,dft,lo,df,lib
from ase.data.g2 import data,molecule_names; from b_shared import sq
from r3_srgga import exc as gexc; GGA=os.environ.get('BASE','lda')!='lda'; MG=os.environ.get('BASE')=='mgga'; from r3_srgga import ec1
BAS=os.environ.get('BAS','def2-tzvp'); H298=lambda s:data[s]['thermal correction']
Z={'H':1,'Li':1,'Be':0,'B':1,'C':2,'N':3,'O':2,'F':1,'Na':1,'Mg':0,'Al':1,'Si':2,'P':3,'S':2,'Cl':1}
def syms(n): return gto.format_atom([(s,p) for s,p in zip(__import__('ase').symbols.Symbols.fromsymbols(__import__('ase').symbols.symbols2numbers(data[n]['symbols'])),data[n]['positions'])],unit='Ang')
def elements(n): return [str(s) for s in __import__('ase').symbols.Symbols(__import__('ase').symbols.symbols2numbers(data[n]['symbols']))]
def ref(n):
    d=data[n]; e=elements(n); h0=d['enthalpy']-d['thermal correction']+sum(H298(x) for x in e); return sum(data[x]['enthalpy'] for x in e)-h0+d['ZPE']
def wgt(t,fr,m):
    W=0
    for f in fr: s,u=np.linalg.eigh(t[f].T@t[f]); s=np.clip(s,0,1); W=W+(u*(1-abs(1-2*s)**(2*m))/2)@u.T
    w,u=np.linalg.eigh(W); k=w>1e-3; return u[:,k]*np.sqrt(w[k])
def molecule(n):
    t0=time.time(); el=elements(n); mol=gto.M(atom=[(a,p) for a,p in zip(el,data[n]['positions'])],basis=BAS,verbose=0); m=scf.RHF(mol).density_fit(); m.kernel()
    if not m.converged: m=m.newton(); m.kernel()
    D=m.make_rdm1(); no=mol.nelectron//2; C=m.mo_coeff; Ks=m.with_df.get_jk(D,with_j=False,omega=None)[1]-m.with_df.get_jk(D,with_j=False,omega=MU)[1]; base=m.e_tot+.25*np.einsum('ij,ij',Ks,D)
    g=dft.gen_grid.Grids(mol); g.level=2; g.build(); r,w=g.coords,g.weights; k=dft.RKS(mol,xc='lda,'); Fk=m.get_hcore()+m.with_df.get_jk(D,with_k=False)[0]+k._numint.nr_rks(mol,g,'lda,',D)[2]
    CO,CV=C[:,:no],C[:,no:]; eo,u=np.linalg.eigh(CO.T@Fk@CO); CO=CO@u; ev,u=np.linalg.eigh(CV.T@Fk@CV); CV=CV@u; S=mol.intor('int1e_ovlp'); T=lo.vec_lowdin(lo.iao.iao(mol,CO),S).T@S; fr=[list(range(a,b)) for _,_,a,b in lo.iao.reference_mol(mol).aoslice_by_atom()]
    aux=df.make_auxmol(mol,'def2-universal-jkfit')
    with mol.with_range_coulomb(MU),aux.with_range_coulomb(MU): I3=df.incore.aux_e2(mol,aux,'int3c2e',aosym='s1'); M2=aux.intor('int2c2e')
    x,U=np.linalg.eigh(M2); q=x>1e-8*x[-1]; I3=I3.reshape(-1,len(x))@(U[:,q]/np.sqrt(x[q])); I3=I3.reshape(mol.nao,mol.nao,-1); out={}
    f=[]
    for lab,mm in(('old',1),('new',4)):
        Qo,Qv=wgt(T@CO,fr,mm),wgt(T@CV,fr,mm); a,b=Qo.shape[1],Qv.shape[1]; B=np.einsum('mnP,mi,na->iaP',I3,CO@Qo,CV@Qv,optimize=True); K=np.einsum('ibP,jaP->iajb',B,B,optimize=True).reshape(a*b,-1); K=(K+K.T)/2; J=B.reshape(a*b,-1); J=J@J.T; V=2*J-K; E1=E2=0; P1=P2=0
        for om,wt in zip(UF[::1],WF[::1]):
            X=0
            for i,e in enumerate(eo): d=np.maximum(ev-e,2e-3); gg=2*d/(d*d+om*om); X=X+np.kron(np.outer(Qo[i],Qo[i]),(Qv.T*gg)@Qv)
            y,Y=np.linalg.eigh(X); y=np.sqrt(np.maximum(y,0)); h=(Y*y)@Y.T; s,v=np.linalg.eigh(h@K@h); Gv=h@v; E1+=wt*Fodd(s).sum(); PG=(Gv*G(s))@Gv.T; P1=P1+wt*PG
            if lab=='new': E2+=.75*wt*f2(s).sum(); s,v=np.linalg.eigh(h@V@h); Gv=h@v; E2+=.25*wt*f2(s).sum(); P2=P2+wt*(.75*PG+.25*(Gv*G(s))@Gv.T)
        f.append((lab+'1',E1,P1,CO@Qo,CV@Qv)); 
        if lab=='new': f.append(('two',E2,P2,CO@Qo,CV@Qv)); tr=float(np.trace(K)); mn=float(ev[0]-eo[-1])
    # bond-flow weight
    nI=T.shape[0]; To=T@CO; Pm=To@To.T; L=np.zeros((nI,nI)); XI=np.linalg.solve(S,T.T)
    for A in fr:
        PA=Pm[np.ix_(A,A)]; TT=PA-PA@PA; Q=sum(Pm[np.ix_(A,B)]@Pm[np.ix_(B,B)]@Pm[np.ix_(B,A)] for B in fr if B is not A); t,u=np.linalg.eigh((TT+TT.T)/2); kk=t>1e-4; ih=u[:,kk]/np.sqrt(t[kk]); nb=.5*(u[:,kk].T@PA@u[:,kk]+ih.T@Q@ih); e,v=np.linalg.eigh((nb+nb.T)/2); e=np.clip(e,0,1); Y=u[:,kk]@v; L[np.ix_(A,A)]=(Y*(4*e*(1-e))**.25)@Y.T
    def red(c): U1,s1,V1=np.linalg.svd(L@T@c,full_matrices=False); kk=s1>1e-3; return XI@(U1[:,kk]*s1[kk]),V1[kk].T
    A1,Qo=red(CO); A2,Qv=red(CV); a,b=A1.shape[1],A2.shape[1]; B=np.einsum('mnP,mi,na->iaP',I3,A1,A2,optimize=True); K=np.einsum('ibP,jaP->iajb',B,B,optimize=True).reshape(a*b,-1); K=(K+K.T)/2; J=B.reshape(a*b,-1); J=J@J.T; V=2*J-K; E1=E2=0; P1=P2=0
    for om,wt in zip(UF,WF):
        Y=0
        for i,e in enumerate(eo): d=np.maximum(ev-e,2e-3); gg=2*d/(d*d+om*om); Y=Y+np.kron(np.outer(Qo[i],Qo[i]),(Qv.T*gg)@Qv)
        y,Z1=np.linalg.eigh(Y); y=np.sqrt(np.maximum(y,0)); h=(Z1*y)@Z1.T; s,v=np.linalg.eigh(h@K@h); Gv=h@v; E1+=wt*Fodd(s).sum(); PG=(Gv*G(s))@Gv.T; P1=P1+wt*PG; E2+=.75*wt*f2(s).sum(); s,v=np.linalg.eigh(h@V@h); Gv=h@v; E2+=.25*wt*f2(s).sum(); P2=P2+wt*(.75*PG+.25*(Gv*G(s))@Gv.T)
    f+=[('flow',E1,P1,A1,A2),('flow2',E2,P2,A1,A2)]; tr=a*b
    X=np.zeros(1+len(f))
    for a in range(0,len(w),4000):
        ao4=mol.eval_gto('GTOval_sph_deriv1',r[a:a+4000]); ao=ao4[0]; ww=w[a:a+4000]; o=ao@C[:,:no]; nn=np.maximum(2*(o*o).sum(1),1e-14); sg=sum((4*(o*(ao4[c]@C[:,:no])).sum(1))**2 for c in(1,2,3)); tau=sum(((ao4[c]@C[:,:no])**2).sum(1) for c in(1,2,3)); DD=np.clip(1-sg/(8*nn)/np.maximum(tau,1e-14),0,1)
        def EM(z): o_,ca,cb=ec1(nn,sg,z,MU); return gexc(nn,sg,z,MU)[0],KOS*o_+DD*(ca+cb)
        EX=EM if MG else (lambda z:gexc(nn,sg,z,MU)) if GGA else (lambda z:sr_exc(nn,z)); x0,c0=EX(0*nn); X[0]+=(ww*(x0+c0)).sum()
        for j,(lab,E,P,A1,A2) in enumerate(f): q=np.einsum('gi,ga->gia',ao@A1,ao@A2).reshape(len(ww),-1); d=np.einsum('gp,gp->g',q@P,q); z=np.sqrt(np.clip(-d/(nn*nn/4),0,1-1e-9)); z[nn<1e-9]=0; x1,c1=EX(z); X[1+j]+=(ww*(x1+c1)).sum()
    o=dict(n=n,el=el,hf=m.e_tot,base=base+X[0],pairs=int(tr),gap=mn,t=time.time()-t0,conv=bool(m.converged))
    for j,(lab,E,*_) in enumerate(f): o[lab]=base+E+X[1+j]; o['st_'+lab]=E
    return o
KOS=float(os.environ.get('KOS','1'))
TAG=('mgga'+(f'k{KOS}' if KOS!=1 else '') if MG else 'gga') if GGA else ''
def eatom_gga(z):
    mol=gto.M(atom=z,basis=BAS,spin=R.AT[z],verbose=0); m=scf.UHF(mol).newton(); m.kernel(); d=np.array(m.make_rdm1()); r,w=R.grid(mol); ao=mol.eval_gto('GTOval_sph_deriv1',r); f=lambda P:np.array([((ao[0]@P)*ao[0]).sum(1)]+[2*((ao[k]@P)*ao[0]).sum(1) for k in(1,2,3)]); A,B=f(d[0]),f(d[1]); T=A+B; n=np.maximum(T[0],1e-13)
    # exchange: exact spin scaling with each spin's own gradient; correlation: total gradient
    from r3_srgga import srx_gga; x=sum(.5*2*np.maximum(q[0],1e-13)*srx_gga(2*np.maximum(q[0],1e-13),4*(q[1:]**2).sum(0),MU) for q in(A,B)); c=gexc(n,(T[1:]**2).sum(0),np.clip((A[0]-B[0])/n,-1+1e-9,1-1e-9),MU)[1]; 
    if MG:
        from r3_srgga import cspin; o1=np.full_like(n,1-1e-9); c=c.copy()
        c+=(KOS-1)*ec1(n,(T[1:]**2).sum(0),np.clip((A[0]-B[0])/n,-1+1e-9,1-1e-9),MU)[0]
        for q,C_,oc in zip((A,B),m.mo_coeff,m.mo_occ):
            if oc.sum()==0: continue
            q0=np.maximum(q[0],1e-13); sq_=(q[1:]**2).sum(0); ta=.5*sum(((ao[k]@C_[:,oc>0])**2).sum(1) for k in(1,2,3)); D_=np.clip(1-sq_/(8*q0)/np.maximum(ta,1e-14),0,1); c=c-(1-D_)*cspin(q0,sq_,o1,MU)
    K=m.get_k(mol,d)-m.get_k(mol,d,omega=MU); return m.e_tot+.5*np.einsum('sij,sij',K,d)+(w*(x+c)).sum()
def atoms():
    fn=f'/tmp/w/g2at_{MU}_{BAS}{TAG}.json'
    if os.path.exists(fn): return json.load(open(fn))
    R.MU=MU; A={}
    for z,s in Z.items(): R.AT[z]=s; A[z]=eatom_gga(z) if GGA else R.eatom(z,BAS); 
    for z,s in Z.items(): m=scf.UHF(gto.M(atom=z,basis=BAS,spin=s,verbose=0)).newton(); m.kernel(); A['HF'+z]=m.e_tot
    json.dump(A,open(fn,'w')); return A
if __name__=='__main__':
    R.MU=MU; A=atoms()
    if npart==0: sys.exit()
    L=names or sorted([n for n in molecule_names if sum(Z[x] and gto.charge(x) for x in elements(n))%2==0 and data[n]['magmoms'] is None and sum(x!='H' for x in elements(n))<=maxh],key=lambda n:len(elements(n))+3*sum(x!='H' for x in elements(n)))[part::npart]
    fn=f'/tmp/w/g2f_{MU}{TAG}_{part}.json'; done=json.load(open(fn)) if os.path.exists(fn) and not names else []; have={d['n'] for d in done}; t0=time.time()
    for n in L:
        if n in have: continue
        try: o=molecule(n)
        except Exception as e: print(n,'FAILED',repr(e)[:80],flush=True); continue
        at=sum(A[x] for x in o['el']); o['ref']=ref(n); k=627.5095; o['AE']={q:(at-o[q])*k for q in('base','old1','new1','two','flow','flow2')}; o['AE']['hf']=(sum(A['HF'+x] for x in o['el'])-o['hf'])*k
        print(f"{n:14s} ref {o['ref']:7.1f} | "+' '.join(f"{q} {v-o['ref']:+6.1f}" for q,v in o['AE'].items())+f" | pairs {o['pairs']} gap {o['gap']:.2f} {o['t']:.0f}s",flush=True); done.append(o); json.dump(done,open(fn,'w'))
