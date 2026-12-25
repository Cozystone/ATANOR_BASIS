"""is it one being or many?  every grown brain in every room, held lives, belly held; and with its memory wiped"""
import sys; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
OP=1901858568; S=(4283,4284,4285); RM='yIL892'; print('brain               '+' '.join(f'   {r}     ' for r in RM)+'  (right / memory wiped, mean of three)')
with torch.no_grad():
    for nm,f in (('infancy s1','out/snap/s1_ADGHKNPR_{}_u600.pt'),('other minds soc7','out/snap/soc7_yIL_{}_u500.pt'),('quick turns b8','out/snap/b8_8_{}_u100.pt'),('names nam2 (home)','out/snap/nam2_9_{}_u800.pt'),('many rules law4','out/snap/law4_2_{}_u1200.pt')):
        try: p=Y.J.load([f.format(s) for s in S])
        except Exception as e: print(nm,'-',e); continue
        o=[]
        for r in RM: a=Y.lives(p,[(r,500)],OP,61,True,floors=(.2,))[r][0].mean().item(); b=Y.lives(p,[(r,500)],OP,61,True,reset=True,floors=(.2,))[r][0].mean().item(); o.append(f'{a:.2f}/{b:.2f}')
        print(f'{nm:19s}',' '.join(o),flush=True)
