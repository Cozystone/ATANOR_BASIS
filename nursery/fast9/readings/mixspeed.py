import sys; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch,time, anyroom as Y, engine as E
OP=1901858568; F=[f'out/snap/one6avg3_{s}_x.pt' for s in (4283,4284,4285,4286)]; M=4; op=torch.full((M,),OP,dtype=torch.int32,device=E.DEV); a=E.lean(E.load(F),0.*torch.zeros(M,device=E.DEV)); o=E.Adam(a); g=torch.Generator(device=E.DEV).manual_seed(3); R='yIL892ADGHKNPRJm'
for u in range(3):
    t=time.time()
    with torch.no_grad(): Z=[Y.lives(E.named(a),[(k,128) for k in R],OP,u,act=True,rec=True)[1],Y.lives(E.named(a),[('2',256),('m',128),('d',128)],OP,u,act=True,rec=True,T=256)[1]]
    torch.cuda.synchronize(); t1=time.time(); E.learn_many(a,o,Z,g,opts=op,gams=[.95,[(256,.99),(128,.99),(128,.95)]],lr=.0008,cuts=[4,4]); torch.cuda.synchronize(); print('living %.1f s learning %.1f s'%(t1-t,time.time()-t1),'peak MB',torch.cuda.max_memory_reserved()>>20,flush=True)
