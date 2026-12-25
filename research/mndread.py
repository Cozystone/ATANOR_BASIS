"""the echo against its twin, read as fixed at 00:0x: held pairs, and the two kinds that hang on the sound just before"""
import sys; sys.path[:0]=['fast11','.']; sys.argv=['x','-']
import torch, anyroom as Y, roomR as R
OP=1901858568; S=(4283,4284,4285); f=lambda x:' '.join('%.3f'%v for v in x)
with torch.no_grad():
    for nm,op in (('mnd1',OP|33554432),('ech0',OP)):
        p=Y.J.load([f'out/snap/{nm}_2_{s}_u300.pt' for s in S]); R.Wr.only=None
        a=torch.stack([Y.lives(p,[('2',1500)],op,900+j,True,floors=(.2,))['2'][0] for j in range(2)]).mean(0); b=torch.stack([Y.lives(p,[('2',1500)],op,900+j,False,floors=(.2,))['2'][0] for j in range(2)]).mean(0); print(nm,'held',f(a.tolist()),'| lived',f(b.tolist()),flush=True)
        for kd,n in (((0,8),'kind x sound-1 (held)'),((1,8),'place x sound-1'),((2,8),'amount x sound-1'),((3,8),'rel-place x sound-1'),((1,7),'place x lamp-1 (held)'),((0,5),'kind x mod4 (held)'),((4,3),'rel-kind x mod2 (held)'),((5,6),'ago x was-good (held)'),((3,1),'rel-place x lamp (held)'),((0,7),'kind x lamp-1')): R.Wr.only=kd; print('   %-24s'%n,f(Y.lives(p,[('2',800)],op,77,True,floors=(.2,))['2'][0].tolist()),flush=True)
        print('   ear',f(p['bank.sixth'].sigmoid().amax(1).tolist()),'wires',f(p['bank.mind'].abs().mean((1,2)).tolist()),flush=True)
