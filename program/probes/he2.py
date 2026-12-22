import os,sys; sys.argv=['x','0','1','0']; os.environ['BAS']='aug-cc-pvqz'; exec(open('/mnt/project-files/dft-tddft/probes/r3_budget.py').read().split("if __name__=='__main__':\n    fn=")[0]); R.MU=MU; R.AT['He']=0
nc=lambda z:0
mol=gto.M(atom='He',basis=BAS,verbose=0); m=scf.RHF(mol).run(); e1=(eatom_gga('He')+2.903724)*627.5; KOS=2.; e2=(eatom_gga('He')+2.903724)*627.5; lr=sum(mp2(mol,m,0))*627.5; print('He err k=1',e1,'k=2',e2,'lrMP2',lr,'k for exact with lr',1+(e1+lr)/(e1-e2),'without lr',1+e1/(e1-e2))
