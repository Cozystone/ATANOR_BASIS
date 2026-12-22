import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import time, torch, infant3 as X, infant2 as I; torch.set_num_threads(1); torch.manual_seed(0)
g=torch.Generator().manual_seed(0); n=I.Infant().eval(); p=sum(q.numel() for q in n.parameters())
with torch.no_grad():
    Z=I.live(n,[I.WC(64,g)],g,True); _,lg,v,_=n(*Z[:4],torch.zeros(1,64,n.hid)); same=float((v-Z[6]).abs().max())
    x=(torch.rand(1,1,3,8),torch.rand(1,1,2),torch.rand(1,1,n.eye.shape[0]*2+9),torch.rand(1,1,8)); h=torch.zeros(1,1,n.hid)
    for _ in range(200): h=n(*x,h)[0]*.9
    t=time.perf_counter()
    for _ in range(1000): h=n(*x,h)[0]*.9
print(X.NET,'weights',p,'MB',round(p*4/2**20,2),'one byte each',round(p/2**20,2),'| kept in life',n.hid,'numbers | one core, one beat ms',round(time.perf_counter()-t,3),'| step = whole',same<1e-4)
