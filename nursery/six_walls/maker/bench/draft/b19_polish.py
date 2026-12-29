# The lead's second road (06:55): NO wire from the ear's sheet to the hand.  The sheet, read backwards, says for every thing in view how it has sounded so far; what is heard is drawn to the nearest of these (a baby's ear does so with the sounds it knows), and only the brain hears that and decides.
# Line written before (the lead): every one of four births above .55, and with the NEIGHBOUR's sheet more than .10 lower.  Beside: raw .47, perfect ear .69, deaf .27.
# touch: what the brain hears when a thing it touched is named: raw | felt (how the thing in my hand has sounded so far, this time included) | view (drawn like a call)      call: raw | view (drawn to the things in view, sharpness beta; c0: how near it must be, else it stays what it is) | true (ceiling: always the right thing's own sound)
# sure: the sheet writes as much as it does not know yet (0: a fifth each time)
import sys, time, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); ex = q['exam_words']; X = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); LN = torch.from_numpy(ln['lines'].astype(np.float32)); unit = lambda x: F.normalize(x, dim=-1); near1 = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); cells = lambda x: (near1(x)[..., :, None] * near1(x)[..., None, :]).flatten(-2)
def table(z): rows = [torch.where((word == int(w)) & ok)[0] for w in ex]; C = torch.zeros(len(rows), max(map(len, rows)), z.shape[1]); Xi = torch.full(C.shape[:2], -1); [(C[i, :len(r)].copy_(z[r]), Xi[i, :len(r)].copy_(r)) for i, r in enumerate(rows)]; return C, torch.tensor([len(r) for r in rows]), Xi, torch.where(Xi >= 0, who[Xi.clamp(min=0)], -1)
V = table(unit(X)); one = unit(torch.randn(int(q['word'].max()) + 1, 128, generator=torch.Generator().manual_seed(3))); PURE = table(one[word]); Old = Rb.Real
class Ear(Old):
    at_touch, at_call, beta, c0, fifth, sure, out, other, hold = 'raw', 'raw', 1000., 0., .2, 0., .1, False, None
    def start(s): super().start(); z = s.hold if s.hold else {}; s.S = z.get('S', torch.zeros(s.n, 128, 64)); s.P = z.get('P', torch.eye(64).expand(s.n, 64, 64) / max(s.sure, 1e-6)); s.hit = torch.zeros(2)
    def sense(s):
        met, was = s.met.clone(), s.base.clone(); super().sense(); x = unit(s.sound); on = s.sound.abs().sum(1) > 0; now = s.now & on; up = (on & ~s.now & (met >= 0)).float(); u = cells(was[s.i, met.clamp(min=0)]) if was.shape[-1] == 8 else torch.zeros(s.n, 64)
        if s.at_touch != 'raw' or s.at_call != 'raw':
            e = x - (s.S @ u[..., None])[..., 0]
            if s.sure: v = u * up[:, None]; Pu = (s.P @ v[..., None])[..., 0]; k = Pu / (1 + (v * Pu).sum(1, keepdim=True)); s.P = s.P - k[:, :, None] * Pu[:, None] + s.out * v[:, :, None] * v[:, None]
            else: k = s.fifth * u
            s.S = s.S + (e * up[:, None])[:, :, None] * k[:, None]; S = torch.roll(s.S, 1, 0) if s.other else s.S; own = torch.einsum('nab,nkb->nka', S, cells(s.look)); has = own.norm(dim=2) > .05; own = unit(own)
            c = torch.where(has, (own * x[:, None]).sum(2), torch.tensor(-9.)); w = (s.beta * torch.cat([c, torch.full((s.n, 1), s.c0)], 1)).softmax(1); near = unit((own * w[:, :3, None]).sum(1) + w[:, 3:] * x)
            if s.at_call == 'true': food = (s.o == s.said[:, None]).float().argmax(1); near_ = torch.where(has[s.i, food][:, None], own[s.i, food], x)
            else: near_ = near
            s.hit += torch.tensor([float((now & (s.o[s.i, c.argmax(1)] == s.said)).sum()), float(now.sum())])
            if s.at_call != 'raw': x = torch.where(now[:, None], near_, x)
            if s.at_touch == 'felt': y = (S @ u[..., None])[..., 0]; x = torch.where((up > 0)[:, None], torch.where((y.norm(dim=1) > .05)[:, None], unit(y), x), x)
            if s.at_touch == 'view': x = torch.where((up > 0)[:, None], near, x)
            if s.hold is not None: s.hold.update(S=s.S, P=s.P, hit=s.hold.get('hit', 0) + s.hit); s.hit = torch.zeros(2)
        s.sound = 1.4 * unit(x @ LN) * on[:, None]
Rb.Real = Ear; t0 = time.time()
def say(name, visits=1, **kw):
    h = {}; o, _ = Rb.go(visits=visits, V=kw.pop('V', V), carry=kw.pop('carry', 'all'), hold=h, **kw); r = o[0]; z = h.get('hit'); print(f'{name:78s} | ' + ' '.join(f'{float(v):.3f}' for v in r[0]) + f'  mean {float(r[0].mean()):.3f}' + (f' | the sheet points right {float(z[0] / z[1].clamp(min=1)):.2f}' if z is not None else '') + (' | visits ' + ' '.join(f'{float(v[0].mean()):.3f}' for v in o) if visits > 1 else '') + f' | {time.time() - t0:.0f} s', flush=True)
say('raw'); say('a perfect ear', V=PURE); say('deaf', says='deaf')
say('touch: as known so far, call: raw', at_touch='felt')
for b in (8., 20., 50., 1000.): say(f'touch: as known so far, call: drawn to what is in view, sharpness {b:g}', at_touch='felt', at_call='view', beta=b)
say('touch and call drawn alike (the same ear), sharpness 1000', at_touch='view', at_call='view'); say('touch and call drawn alike, sharpness 20', at_touch='view', at_call='view', beta=20.); say('touch raw, call drawn, 1000', at_call='view')
say('ceiling: at the call always the right thing as known so far', at_touch='felt', at_call='true')
for b in (20., 1000.): say(f'SURE sheet, touch as known so far, call drawn {b:g}', at_touch='felt', at_call='view', beta=b, sure=1.)
say('SURE, nothing is less sure again', at_touch='felt', at_call='view', sure=1., out=0.); say('SURE, ceiling', at_touch='felt', at_call='true', sure=1.); say('SURE, nothing less sure again, ceiling', at_touch='felt', at_call='true', sure=1., out=0.); say('SURE, touch raw, call drawn', at_call='view', sure=1.); say('SURE, touch and call drawn alike', at_touch='view', at_call='view', sure=1.)
B_ = dict(at_touch='felt', at_call='view', sure=1.); say("SURE, the NEIGHBOUR's sheet", other=True, **B_); say('SURE, deaf', says='deaf', **B_); say('SURE, a wrong name at the call', says='wrong', **B_); say('SURE, the name without the lamp', lampon=False, **B_); say('SURE, things stay', staying=True, **B_); say('SURE, three films', three=True, **B_); say('SURE, other dice', seed=11, **B_); say('SURE, six visits, all goes on', visits=6, **B_); say('SURE, six visits, the brain emptied', visits=6, carry='none', **B_); say('raw, six visits, all goes on', visits=6)
