"""One door for every exam: which file lives a net, where its brains are, which of its memories is hushed. (24 December 23:40)
env  TAG            the rearing's name (default full<net>; the nine-house infants are fullmore and fullduo)
     FROM=wide      brains reared with another organ, given this one: a look inside, not a being of its own (ASKS2=1: with the question about its own acts)
     MUTE=1|organ   the large memory recalls, but the wishes do not hear it; net duo also knows sheet and both
     KEEP1=1        the old wide memory may not fade"""
import os, torch
from infant2 import DEV
def who(net, seeds, at='end', home='U'):
    E = os.environ.get; Bd = __import__({'duo': 'being'}.get(net, net if net in ('ears', 'cells', 'cells2') else 'broad')); FROM = E('FROM', net); TAG = E('TAG', 'full' + FROM); notes = [f'TAG {TAG}'] if E('TAG') else []
    def load(s):
        f = f'out/inf{TAG}-{FROM}_{home}_{s}.pt' if at == 'end' else f'out/snap/{TAG}_{home}_{s}_u{at}.pt'; q = torch.load(f, weights_only=True, map_location=DEV)
        return q if FROM == net else Bd.adopt({k: v.cpu() for k, v in q.items()}, int(s) + 1000 * int(E('ASKS2', 0)))
    sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float().to(DEV) for q in sd]) for k in sd[0] if k != 'eye'}
    if FROM != net: notes.append(f'in brains of {FROM}')
    if E('KEEP1') == '1': p['gate.weight'][:, 1] = 0; p['gate.bias'][:, 1] = 20.; notes.append('NOT ALLOWED TO FADE')
    if E('MUTE') and net == 'duo': Bd.MUTE = 'organ' if E('MUTE') == '1' else E('MUTE'); notes.append(f'MEMORY SILENT: {Bd.MUTE}')
    elif E('MUTE'):
        assert net in ('wide', 'ears', 'cells', 'cells2'), 'this net has no large memory to hush'; h0 = Bd.heads; Bd.heads = lambda p_, look, sound, y, q, *M_: h0(p_, look, sound, y, q * 0, *M_); notes.append('MEMORY ALONE SILENT')
    return Bd, p, (' | '.join([''] + notes))
f3 = lambda x: ' '.join(f'{v:.3f}' for v in x.tolist())
