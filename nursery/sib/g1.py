"""gate 1 again, with the room of causes that took the place of B on 12-23 (02:15: B is not worth learning, knowing the cause lifts a life from .990 to .992; 02:50: R in its place).
Fixed before the reading (12-29 22:20 KST): rooms A R C D G, belly .2, 2000 lives, sheet 99701, right share above the larger of (wiped self, floor) by .15 in all five; floors A .61, R .52, C .34, G .50, D none.  First the child 4286 with the brain it lives with; the siblings only beside it."""
import sys; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, plain_5 as J, anyroom as Y
OP=1901858568; FL=dict(A=.61,R=.52,C=.34,G=.50,D=0.,B=.51); F=[f'out/snap/one5_yIL892ADGHKNPRJm_{s}_u300.pt' for s in (4286,4283,4284,4285)]; p=J.load(F); ok=torch.ones(4,dtype=torch.bool)
with torch.no_grad():
    for k in 'ARCDGB':
        a,w=J.sit(p,k,2000,99701,OP,fed=True),J.sit(p,k,2000,99701,OP,wipe=True,fed=True); d=a-w.clamp(min=FL[k]); 
        if k!='B': ok&=d>=.15
        print(k,'right',' '.join('%.3f'%x for x in a.tolist()),'| wiped',' '.join('%.3f'%x for x in w.tolist()),'| lead',' '.join('%+.3f'%x for x in d.tolist()),'(not counted)' if k=='B' else '',flush=True)
print('all five:',ok.tolist(),'order 4286 4283 4284 4285')
