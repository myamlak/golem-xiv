"""C6 of the RANGE-SEPARATED oscillator field (cloud variance + 1/(4 mu^2)), HF orbitals, for atoms, molecules and hydrogen chains."""
import sys,os; os.environ['XC']='hf'; src=open('/mnt/project-files/dft-tddft/probes/a_rsh.py').read(); src=src[:src.rindex("if __name__=='__main__':")]; exec(src)
import json; MM=json.load(open(P+'mols.json'))
for k in sys.argv[2].split(','):
    q=energy([(p.split()[0],tuple(map(float,p.split()[1:])),0) for p in MM[k][0].split(';')],sys.argv[1]); print(f'{k:6s} mu {MU} C6 {q[5]:9.2f} ref {MM[k][1]:9.2f} {100*(q[5]/MM[k][1]-1):+4.0f}%  Ec_lr {q[2]:.4f}',flush=True)
