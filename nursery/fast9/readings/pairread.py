"""room o: right share in the last quarter of a 256-look life for every pair of clues, belly held.  python tmp/pairread.py N DICE FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I, roomO as O
OP=1901858568; n,dice=int(ARG[0]),int(ARG[1]); F=ARG[2:]; M=len(F); p=Y.J.load(F); T=256
c=torch.zeros(9,9,M,device=Y.DEV); a=torch.zeros(9,9,M,device=Y.DEV); m_=torch.arange(M,device=Y.DEV).repeat_interleave(n)
class Q(O.Wo):
    def step(s,x):
        al=s.alive.clone(); r=super().step(x)
        if s.t>T*3//4: lo,hi=s.pair.min(1).values,s.pair.max(1).values; lo,hi=torch.where(s.solo,s.pair[:,0],lo),torch.where(s.solo,s.pair[:,0],hi); c.index_put_((lo,hi,m_),(r[2]&al).float(),accumulate=True); a.index_put_((lo,hi,m_),al.float(),accumulate=True)
        return r
I.WORLDS['now']=Q
with torch.no_grad():
    for hid in (False,True): Y.lives(p,[('now',n)],OP,dice+hid,hid,floors=(.2,),T=T)
z=(c/a.clamp(min=1)); s=z.mean(2)
print('          '+' '.join('%6s'%x[:6] for x in O.NAMES)+'   (diagonal: a single clue; * held)')
for i in range(9): print('%-9s '%O.NAMES[i]+' '.join('      ' if j<i else '%5.2f%s'%(s[i,j],'*' if (i,j) in O.HELD else ' ') for j in range(9)))
S=[0,3,4,6,8]; X=[1,2,5,7]; f=lambda L:' '.join('%.2f'%v for v in torch.stack([z[i,j] for i,j in L]).mean(0).tolist())
print('single: sensed',f([(i,i) for i in S]),'| inner',f([(i,i) for i in X]))
print('pairs: both sensed',f([(i,j) for i in S for j in S if i<j]),'| one inner',f([(min(i,j),max(i,j)) for i in S for j in X]),'| both inner',f([(i,j) for i in X for j in X if i<j]))
