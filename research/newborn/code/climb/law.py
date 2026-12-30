"""Two mends to the lead's bench, as a twin of it (na, 12-31): same doors, same doings.
 ONE LAW   the look of a new thing is the look of the old one turned the way the stuff used on it turns things (four turns, one for each raw stuff, the same at every grade ; nothing is ever lost by a turn, so no two things come to look alike), and what it wants is read from its look by one law.  So who has grasped the law can call up the look of a thing NOBODY HAS EVER MADE, and that look is true.
           (In place.py a new look is drawn by lot even with HINT=1: what works can be known there, but what will come of it cannot, so there is nothing true to wish for beyond what has been.)
           shuffled=True: same looks drawn by lot, same number of grades, nothing helps from one to the next.
 CRUMBLING with chance 1/last an act a made thing falls back ONE grade, to what it was made from, instead of vanishing.  When it vanishes the place itself has a last grade: height stops at about last / (acts a grade), for the one who knows too.
           Price of this: the place no longer asks her to KEEP the low grades.  So the ruler must ask it (stones made long ago, and the knock to raw stuff)."""
import torch; from place import Place
class Law(Place):
    def __init__(s,n=512,spots=6,D=16,seed=0,hint=1.,last=100,noise=False,top=2000,dev='cuda',fall=3,shuffled=False):
        super().__init__(n,spots,D,seed,0.,10**12,noise,top,dev,fall); s.wear=last; g=torch.Generator().manual_seed(seed+500); shuffled=shuffled or hint==0; un=lambda x: x/x.norm(dim=-1,keepdim=True)
        turn=[torch.linalg.qr(torch.randn(D,D,generator=g))[0] for _ in range(5)]; A=turn[4][:4]; L=torch.zeros(top+1,4,D); L[0]=un(torch.randn(4,D,generator=g)); right,out=torch.zeros(top,4,dtype=torch.long),s.out.cpu()
        for z in range(top):
            right[z]=(L[z]@A.T).argmax(-1); L[z+1][out[z]]=torch.stack([L[z][k]@turn[int(right[z][k])] for k in range(4)])
        if shuffled: L[1:]=un(torch.randn(top,4,D,generator=g))
        s.right=right.to(dev); s.look=L.to(dev)*D**.5; s.back1=s.out.argsort(1)
    def do(s,a):
        super().do(a); q=s.r(s.n,s.S+1)<1/s.wear; m=q[:,:-1]&(s.gr>0); b=s.back1[(s.gr-1).clamp(min=0),s.ki]; s.ki=torch.where(m,b,s.ki); s.gr=torch.where(m,s.gr-1,s.gr); m=q[:,-1]&(s.hg>0); b=s.back1[(s.hg-1).clamp(min=0),s.hk]; s.hk=torch.where(m,b,s.hk); s.hg=torch.where(m,s.hg-1,s.hg)
if __name__=='__main__':
    for sh in (False,True):
        P=Law(8,dev='cpu',shuffled=sh); L=P.look.reshape(-1,P.D); u=torch.cdist(L,L); u.fill_diagonal_(9); print('shuffled' if sh else 'one law ','nearest two looks',round(float(u.min()),2),'| how often each stuff is the right one',(torch.bincount(P.right.flatten(),minlength=4)/P.right.numel()).tolist())
