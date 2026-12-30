"""python draw.py NAME OUT.png      on a day it never lived: what its eye had, what it foresaw .8 and 1.6 s on, what came"""
import sys, torch, numpy as np, cv2
from brain import *; from lives import Lives; import live
def paint(x,g):      # 80 48 (-1..1) and where the eye was -> 256 256 3, widest ring first, the sharp middle last
    x=((x.float().clamp(-1,1)+1)/2).view(5,4,4,3,4,4).permute(0,3,1,4,2,5).reshape(5,3,16,16).permute(0,2,3,1).cpu().numpy(); o=np.zeros((256,256,3),np.float32)
    for r in (4,3,2,1,0):
        w=16*2**r; x0,y0=[int(min(max(float(c)*256-w/2,0),256-w)) for c in g]; o[y0:y0+w,x0:x0+w]=cv2.resize(x[r],(w,w),interpolation=cv2.INTER_LINEAR if r else cv2.INTER_NEAREST)
    return (o*255).astype(np.uint8)
@torch.no_grad()
def main():
    n,T=8,15; m=Brain().cuda(); m.load_state_dict(torch.load(f'{live.R}out/{sys.argv[1]}.pt',weights_only=True,map_location='cuda')['m']); m.eval(); L=Lives(n,T,5,True); v=View(n,'cuda'); ear=Ear('cuda'); mood=m.fresh(n,'cuda'); rows=[]
    for r in range(14):
        e,a,c=[x.cuda() for x in L.next()]; o=[v.look(View.colour(e[:,t])) for t in range(T)]; x=torch.stack([Brain.cut_eye(y[0]) for y in o],1); g=torch.stack([y[1] for y in o],1); a=Brain.cut_ear(ear(a).flatten(0,1)).view(n,T,8,160)
        with torch.autocast('cuda',torch.bfloat16): M,_=live.run(m,mood,None,x,a,g,c)
        mood=M[:,-1].float()
        if r in(9,13):
            for i in range(0,n,2):
                t=5; P=[paint(x[i,t,:,:48]*2-1,g[i,t])]
                for j,k in ((2,4),(3,8)):
                    with torch.autocast('cuda',torch.bfloat16): p,*_=m.foresee(M[i:i+1,t],g[i:i+1,t],g[i:i+1,t+k],j,x[i:i+1,t],a[i:i+1,t])
                    P+=[paint(p[0],g[i,t+k]),paint(x[i,t+k,:,:48]*2-1,g[i,t+k])]
                rows.append(np.concatenate([np.pad(q,((4,4),(4,4),(0,0)),constant_values=255) for q in P],1))
    cv2.imwrite(sys.argv[2],np.concatenate(rows,0)[...,::-1]); print('drawn'); import os; sys.stdout.flush(); os._exit(0)
main()
