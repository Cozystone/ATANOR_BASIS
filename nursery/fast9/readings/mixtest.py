import sys; F=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, engine as E
OP=1901858568; M=len(F); op=torch.full((M,),OP,dtype=torch.int32,device=E.DEV); a=E.lean(E.load(F),0.*torch.zeros(M,device=E.DEV)); b=a.clone()
with torch.no_grad(): Z=Y.lives(E.named(a),[('I',128),('9',128)],OP,5,act=True,rec=True)[1]
G=lambda: torch.Generator(device=E.DEV).manual_seed(3); s=a.clone()
E.learn(a,E.Adam(a),Z,G(),opts=op,lr=.0008); E.learn_many(b,E.Adam(b),[Z],G(),opts=op,gams=[.95],lr=.0008); print('moved',float((a-s).abs().max()),'one kind, old against new',float((a-b).abs().max()))
c=s.clone(); E.learn(c,E.Adam(c),Z,G(),opts=op,lr=.0008); print('old against itself',float((a-c).abs().max()))
