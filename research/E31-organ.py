"""The price of a memory that keeps WHAT, WHERE and WHEN together (12-24 16:50). No rearing, no knowledge of the rule's form: the very lives an existing brain lived are shown to plain memories that start empty in every life.
Each memory foretells what would come of touching each thing, is put right by what came, and we ask at every beat whether the act it favours is the right one.
  look   key = the look alone, straight hands (what the present sheet can look things up by)
  +hand  the same, and it keeps what each act reached
  4D add key = every joining of (look | place | each measure | look at a place) with (nothing | lamp | sound | hunger); mended by adding
  4D mul the same cells, mended by multiplying (a strong cell changes more): what matters should stand out among many after few tries
python organ.py BRAIN ROOMS"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
B, RM = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]; os.environ['ROOMS_'] = ''
import torch, flock as F, infant2 as I, drawrooms as R, frozen2 as Z
from torch.nn import functional as T
dv = dict(device=F.DEV); K, D, PERMS = I.K, I.D, I.PERMS; N = int(os.environ.get('N', 512)); ETA, MUL, SHARE = float(os.environ.get('ETA', .5)), float(os.environ.get('MUL', 2.)), float(os.environ.get('SHARE', .02)); CAP = 4
class Mem:
    """what: up to CAP looks met get a cell each; cells join what/where/measures with the moment"""
    def __init__(s, n): s.n = n; s.i = torch.arange(n, **dv); s.pro = torch.zeros(n, CAP, D, **dv); s.used = torch.zeros(n, dtype=torch.long, **dv); s.T = torch.eye(K + 1, **dv).expand(n, -1, -1).clone(); s.T0 = s.T.clone(); s.S = torch.zeros(n, D, **dv); s.w = None
    def feats(s, look, lamp, sound, store):
        n = s.n
        for j in range(K):      # a look never met gets a cell of its own
            c = (s.pro * look[:, j:j + 1]).sum(2) / (look[:, j].norm(dim=1, keepdim=True) + 1e-6) / s.pro.norm(dim=2).clamp(min=1e-6); new = (c.amax(1) < .95) & (s.used < CAP); s.pro[s.i[new], s.used[new]] = look[new, j]; s.used += new.long()
        c = torch.einsum('npd,njd->njp', s.pro, look) / (look.norm(dim=2)[:, :, None] + 1e-6) / s.pro.norm(dim=2).clamp(min=1e-6)[:, None]; what = (c > .95).float(); where = torch.eye(K, **dv).expand(n, -1, -1); m = look / look.abs().amax((1, 2), keepdim=True).clamp(min=1e-6); meas = torch.cat([m.clamp(min=0), (-m).clamp(min=0)], 2)
        base = torch.cat([what, where, meas, (what[:, :, :, None] * where[:, :, None]).flatten(2)], 2); on = lambda b: torch.stack([b.float(), 1 - b.float()], 1); ctx = torch.cat([torch.ones(n, 1, **dv), on(lamp > .5), on(sound), on(store < .5)], 1); return (base[:, :, :, None] * ctx[:, None, None]).flatten(2)
def go(p, k, n, seed, own=None):
    g = torch.Generator(**dv).manual_seed(seed); I.Base.floor = .2; W = I.WORLDS[k](n, g, True); h = torch.zeros(1, n, F.HID['corr'], **dv); felt = torch.zeros(n, D + 2 * I.A + 1, **dv); eye = torch.eye(I.A, **dv); i = torch.arange(n, **dv); M = Mem(n); wa = wp = wm = None; ok = {q: [] for q in ('look', '+hand', '4D add', '4D mul')}; al = []
    for t in range(I.L):
        W.sense(); V = lambda x: x.view(1, 1, n, *x.shape[1:]); lk = W.look.clone(); h, lg, _, _ = F.fwd('corr', p, V(lk), V(torch.stack([W.store, W.lamp], 1)), V(felt), V(W.sound), h); want = (W.wire == W.best[:, None]).int().argmax(1); al.append(W.alive.clone())
        f = M.feats(lk, W.lamp, W.sound[:, 0] > 0, W.store); C = f.shape[2]
        if wa is None: wa = torch.zeros(n, C, **dv); U = 6.; wp = torch.full((n, C), U / 2 / C, **dv); wm = wp.clone()
        v = {'look': (lk * M.S[:, None]).sum(2), '4D add': (f * wa[:, None]).sum(2), '4D mul': (f * (wp - wm)[:, None]).sum(2)}; v['+hand'] = v['look']; act = {}
        for q, x in v.items(): val = torch.einsum('nae,ne->na', M.T0 if q == 'look' else M.T, T.pad(x, (0, 1), value=-.1)); act[q] = (val + 1e-4 * torch.rand(n, I.A, generator=g, **dv)).argmax(1); ok[q].append(act[q] == want)
        a = torch.multinomial(lg.view(n, I.A).softmax(1), 1, generator=g)[:, 0] if own is None else act[own]; vv = W.v.clone(); r, e, _, pr, _ = W.step(a); tch = (e < K).float()[:, None]; j = e.clamp(max=K - 1); y = torch.where(vv[i, j] > 0, 1., -.5)
        M.T[i, a] += .7 * (eye[e] - M.T[i, a]); x = lk[i, j]; M.S += tch * ETA * (y - (x * M.S).sum(1))[:, None] * x / x.square().sum(1, keepdim=True).clamp(min=1e-6)
        fe = f[i, j]; wa = wa + tch * ETA * (y - (fe * wa).sum(1))[:, None] * fe / fe.square().sum(1, keepdim=True).clamp(min=1e-6)
        er = (y - (fe * (wp - wm)).sum(1))[:, None]; wp = wp * (MUL * er * fe * tch).exp(); wm = wm * (-MUL * er * fe * tch).exp(); z = (wp.sum(1) + wm.sum(1))[:, None] / U; wp, wm = [(1 - SHARE) * q / z + SHARE * U / 2 / C for q in (wp, wm)]
        felt = torch.cat([T.pad(lk, (0, 0, 0, 1))[i, e], eye[e], eye[a], r[:, None] * 10], 1) * W.alive.float()[:, None]
    I.Base.floor = 0.; al = torch.stack(al); return {q: (torch.stack(x), al) for q, x in ok.items()}
if __name__ == '__main__':
    sd = {k: v.float() for k, v in torch.load(B, weights_only=True, map_location=F.DEV).items() if k != 'eye'}; p = {k: v[None] for k, v in sd.items()}; s = lambda x, a, b: float((x[0][a:b] & x[1][a:b]).sum() / x[1][a:b].sum()); tot = {}
    print(f'{os.path.basename(B)[7:-3]}: right acts at beats 24-64, memories watching the lives of this brain'); q4 = ('look', '+hand', '4D add', '4D mul')
    for k in RM:
        o = go(p, k, N, 5); print(f'  {k} {R.name(R.ROOMS[k]) if k in R.ROOMS else "":24s} ' + ' '.join(f'{q} {s(o[q], 24, 64):.2f}' for q in q4), flush=True)
        for q in q4: tot.setdefault(q, []).append(s(o[q], 24, 64))
    print('  mean' + ' ' * 23 + ' '.join(f'{q} {sum(v) / len(v):.2f}' for q, v in tot.items()))
