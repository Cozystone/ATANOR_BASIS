"""All eight rooms, exam by exam, and which rooms are over the bar (gap .15).   python seasonread.py TAG"""
import json,os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import flock as F
for s in (81,82,83):
    for e in json.load(open(f'out/inf{sys.argv[1]}-unit_ADGHKNPR_{s}.json')):
        h=e['hidden_fed']; print(sys.argv[1],s,e['u'],' '.join(f"{k} {h[k]:.2f}{'*' if F.gap(e,k)>=.15 else ' '}" for k in 'ADGHKNPR'),'mean',round(sum(h[k] for k in 'ADGHKNPR')/8,3))
