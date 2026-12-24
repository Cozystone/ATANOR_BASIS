"""Gate 3 with the new memory (12-24 22:35): one infant, eight rooms A D G H K N P R (and the open house U), every one with its own lives side by side.
Only the doorway is new: Mix puts several rooms behind one door, so that cells.live (one room at a time) can live them all in one stroke. Brain, memory, lessons, learning: cells.py, untouched.
   QUEUE=.. EXAM=ADGHKNPRU python g3.py SLOTS                      rear (lines of the queue as in flock.py)
   python g3.py look ROOMS N FILE [FILE ..]                        grown brains in rooms, nothing learnt:  FILE = out/...pt
   python g3.py check                                              living mixed rooms against the same life read at one stroke"""
import os, sys, time, json, torch
_argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import cells as C, broad as Bd, flock as F, infant2 as I, laws as Lw
sys.argv = _argv
from infant2 import DEV, K, D, A, W, L
one_room = C.live
class Mix:
    """rows of many rooms behind one door; plan: for every infant a dict room -> lives (every infant the same total)"""
    def __init__(s, plan, g, hid):
        M, n = len(plan), sum(plan[0].values()); at = [0] * M; s.ws, s.rows = [], []
        for k in sorted({k for q in plan for k in q}):
            r = []
            for m, q in enumerate(plan): c = q.get(k, 0); r.append(torch.arange(c) + m * n + at[m]); at[m] += c
            r = torch.cat(r).to(DEV)
            if len(r): w = I.WORLDS[k](len(r), g, hid); s.ws.append(w); s.rows.append(r); w.drain = w.drain * (F.HUNGER if k in F.HUNGRY and not hid else 1)
        s.cut = [len(r) for r in s.rows]; s.order = torch.cat(s.rows); s.back = s.order.argsort()
    def __setattr__(s, k, v):
        if k == 'harm': [setattr(w, 'harm', v[r]) for w, r in zip(s.ws, s.rows)]
        else: object.__setattr__(s, k, v)
    def __getattr__(s, k):
        if k in ('look', 'store', 'lamp', 'sound', 'alive'): return torch.cat([getattr(w, k) for w in s.ws])[s.back]
        raise AttributeError(k)
    def sense(s): [w.sense() for w in s.ws]
    def step(s, a): return [torch.cat(x)[s.back] for x in zip(*[w.step(x) for w, x in zip(s.ws, a[s.order].split(s.cut))])]
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, beats=L, worlds=None, carry=None):
    if net in ('gru', 'hebb', 'corr', 'unit', 'big') and worlds is None and beats == L: return Bd.old_live(net, p, plan, g, hid, harm, act, reset)      # flock.live knows many rooms already
    if worlds is not None or (net != 'cells' and all(len(q) == 1 for q in plan)): return one_room(net, p, plan, g, hid, harm, act, reset, beats, worlds, carry) if net == 'cells' else Bd.live(net, p, plan, g, hid, harm, act, reset, beats, worlds)
    M, G, out = len(plan), C.GROUP, []; n = sum(plan[0].values())
    for a in range(0, M, G):
        q = {k: v[a:a + G] for k, v in p.items()}; pl = plan[a:a + G]; go = lambda pl, door: (one_room if net == 'cells' else Bd.live)(net, q, pl, g, hid, None if harm is None else harm[a:a + G], act, reset, beats, door)
        if act: out.append(go([{'mix': n}] * len(pl), lambda N, g, hid, pl=pl: Mix(pl, g, hid)))
        else: Z = [go([{k: c}] * len(pl), None) for k, c in pl[0].items()]; out.append([torch.cat(z, 2) for z in zip(*Z)])      # exam: room after room, for the card's sake
    return [torch.cat(z) for z in zip(*out)]
@torch.no_grad()
def exam(net, p, kinds, n=int(os.environ.get('NX', 1024)), seed=880000):
    """flock.exam without the lived form (never used for the line) and with n lives a room"""
    M = len(next(iter(p.values()))); outs = [{} for _ in range(M)]
    for name, reset, say in (('hidden', False, 'true'), ('hidden_silent', False, 'silent'), ('hidden_swapped', False, 'swapped'), ('hidden_fed', False, 'true'), ('hidden_fed_wiped', True, 'true')):
        ks = [k for k in kinds if k == 'H'] if name in ('hidden_silent', 'hidden_swapped') else sorted(kinds)
        for o in outs: o[name], o[name + '_alive'], o[name + '_touch'] = {}, {}, {}
        if not ks: continue
        I.Base.floor = .2 if 'fed' in name else 0.; I.WH.say = say; g = torch.Generator(device=DEV).manual_seed(seed); Z = live(net, p, [{k: n for k in ks}] * M, g, True, reset=reset); I.Base.floor = 0.; I.WH.say = 'true'
        for j, k in enumerate(ks):
            c = slice(j * n, j * n + n); a, al, ok, pr = (Z[q][:, :, c] for q in (4, 8, 9, 10)); tot = pr.sum((1, 2)).clamp(min=1); r = (ok * pr).sum((1, 2)) / tot; v = al[:, -1].mean(1); to = ((a < K) * pr).sum((1, 2)) / tot
            for m in range(M): outs[m][name][k], outs[m][name + '_alive'][k], outs[m][name + '_touch'][k] = round(float(r[m]), 3), round(float(v[m]), 2), round(float(to[m]), 3)
    return outs
F.live, F.exam, F.make, F.learn = live, exam, C.make, C.learn; F.FLOOR['A'] = .61      # A's pass line .76, as mended on 23 December (E31)
@torch.no_grad()
def misled(net, p, n=2048, seed=880000):
    """room G, exam form: right among the never-met far pairs in which the mean of the feelings so far says the opposite (above .50 = it infers, the condition of 23 December)"""
    M = len(next(iter(p.values()))); out = []
    for m in range(M):
        q = {k: v[m:m + 1] for k, v in p.items()}; g = torch.Generator(device=DEV).manual_seed(seed); box = []
        class G_(I.WORLDS['G']):
            def start(s): super().start(); s.sum = torch.zeros(s.n, s.m, device=DEV); s.cnt = torch.zeros(s.n, s.m, device=DEV); box.append(s); s.wrong = []
            def sense(s):
                super().sense(); d = (s.look[:, :, None] - s.base[:, None]).abs().sum(3); s.who = d.argmin(2); s.real = s.look.abs().sum(2) > 1e-6; mean = (s.sum / s.cnt.clamp(min=1)).gather(1, s.who); good, bad = s.v.argmax(1), s.v.argmin(1); s.wrong.append(s.probe & (mean[s.i, good] < mean[s.i, bad]))
            def step(s, a): e = s.eff(a); v = torch.where(e < K, s.v[s.i, e.clamp(max=K - 1)], 0.); w = s.who[s.i, e.clamp(max=K - 1)]; on = ((e < K) & s.real[s.i, e.clamp(max=K - 1)]).float(); r = super().step(a); s.sum[s.i, w] += v * on; s.cnt[s.i, w] += on; return r
        I.Base.floor = .2; Z = (one_room if net == 'cells' else Bd.live)(net, q, [{'G': n}], g, True, worlds=G_); I.Base.floor = 0.; w = torch.stack(box[0].wrong).float()[None]; out.append(round(float((Z[9] * w).sum() / w.sum()), 3))
    return out
if __name__ == '__main__' and sys.argv[1] == 'check':
    p = C.stack([1, 2, 3]); g = lambda: torch.Generator(device=DEV).manual_seed(1); n = int(os.environ.get('N', 48)); plan = [{'A': n // 4, 'D': n // 4, 'H': n // 4, 'U': n - 3 * (n // 4)}, {'G': n // 2, 'K': n - n // 2}, {'N': n // 3, 'P': n // 3, 'R': n - 2 * (n // 3)}]; p['read.weight'] = p['read.weight'] * 5
    Z = live('cells', p, plan, g(), act=True, harm=torch.tensor([.3, .5, 1.], device=DEV)); lg, v, fo = C.whole_life(p, *Z[:4], Z[12], Z[11]); al = Z[8]; own = lg.log_softmax(3).gather(3, Z[4][..., None])[..., 0]; big = lambda x: [round(float(y), 6) for y in (x.abs() * al).amax((1, 2))]
    print('mixed rooms: beat by beat against one stroke, wishes', big(own - Z[5]), 'worth', big(v - Z[6]))
    q = {k: x[:1] for k, x in p.items()}; torch.manual_seed(0); a = live('cells', q, [{'D': 32}], g(), act=True); b = one_room('cells', q, [{'D': 32}], g(), act=True); print('one room through the door and without it: same acts', bool((a[4] == b[4]).all()), 'same feelings', bool((a[7] == b[7]).all()))
elif __name__ == '__main__' and sys.argv[1] == 'look':
    rooms, n, fs = sys.argv[2], int(sys.argv[3]), sys.argv[4:]; sd = [torch.load(f, weights_only=True) for f in fs]; net = os.environ.get('NET', 'cells'); p = {k: torch.stack([q[k].float() for q in sd]).to(DEV) for k in sd[0] if k != 'eye'}; t0 = time.time(); es = exam(net, p, rooms, n)
    print('grown brains in rooms, exam form, everyone fed:  right / wiped / line gap')
    for f, e in zip(fs, es): print(os.path.basename(f)[:-3], '|', ' | '.join(f"{k} {e['hidden_fed'][k]:.2f}/{e['hidden_fed_wiped'][k]:.2f} {F.gap(e, k):+.2f}" for k in sorted(rooms)), f'| {time.time() - t0:.0f} s', flush=True)
    if 'G' in rooms: print('room G, where the mean feeling misleads (above .50 = it infers):', misled(net, p))
    json.dump(dict(zip(fs, es)), open(f"tmp/g3_look_{net}_{os.environ.get('NOTE', '')}.json", 'w'))
elif __name__ == '__main__':
    src = open('flock.py', encoding='utf-8').read(); body = src[src.index("if __name__ == '__main__':"):].replace("if __name__ == '__main__':", 'if True:', 1); exec(compile(body, 'flock.py main', 'exec'), vars(F))
