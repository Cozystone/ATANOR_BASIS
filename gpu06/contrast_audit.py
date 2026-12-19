import sys
sys.dont_write_bytecode=True
from retention import *
w=worlds(12,200,70103)
l=np.mean([np.mean((v[:,:,1]-.2*v[:,:,0])**2,1) for v in w],0)
print('reference',l,(l<=.11).sum(),(l<=.1043).sum())
# Independent CPU check of signed update and original initial prediction spread.
g=genomes(65536,seed=seed)
def predict(g,x,s):
    q=np.full((len(g),8),.125)
    def phase(h0,x):
        b=q*(.875 if s else 1.)
        i=np.arange(len(q))
        for v in g[:,:24].T:
            a=v&7
            t=v>>3&7
            h=v>>6&15
            sign=v&1024!=0
            k=(v>>11)/32768.
            if s:
                m=np.where(h==10,1.,q[i,a]*np.where(h<8,q[i,h&7],np.where(h==h0,x,0.)))
                f=np.where(sign,-k,k)*m
            else:
                m=np.where(h<8,q[i,h&7],np.where(h==10,1.,.5+.5*x))
                f=k*q[i,a]*np.where((h==8)|(h==9),h==h0,True)*np.where(sign,1-m,m)
                b[i,a]-=f
            b[i,t]+=f
        return b.clip(-1,1) if s else b
    weight=g[:,24:28].copy().view('<i2')/32767.
    for u,v in x:
        q=phase(8,u)
        yield (weight*q).sum(1)
        q=phase(9,v)
for s in (False,True):
    print('variance',s,np.var([next(predict(g,[(x,0)],s)) for x in (-1,1)]))
    kernels['warp']=signed if s else flow
    w=data(1,64,.8,661,1,1)
    y=np.array(list(predict(g[:512],w[0],s)))
    delta=np.mean((y-w[0,:,1,None])**2,0)-run('warp',cp.asarray(g[:512]),cp.asarray(w))[1].get()
    print('max error',abs(delta).max())
    assert abs(delta).max()<1e-5
