"""The same links, asked while she lives on (12-30 08:08, seat na ; the lead 08:02, seat memory's finding ; the founder's word of 12-27: score three ways, fresh, lived on, memory wiped).
   Links frozen.  From an empty mind she goes through DOORS rooms of the kind in a row, 64 looks each ; her mind and what the hand has just felt go through every door as they are ; the belly is set to a half at every door, as in the exam, so that the mind is the only thing in which this ruler differs from the first (seat memory's way, memory_seat/lived_mind.py 'on').   Counted from the second room on: the looks the exam asks about, had she to take one of the three.
   Every copy goes through the very same rooms (same_lives.same).   Not taken out of the run as it stood: a mind that comes from other rooms misleads (seat memory: -.04 in k, -.02 in w), so a copy that has just come from the kind would win without having learnt anything.
   lived_on(T2, p, kind, n, seed, doors)  ->  four counts (hand, knows, rests, rests when hungry) x copies, rooms 2 .. DOORS ; and 'knows' room by room (doors x copies)"""
import torch
from same_lives import same
def lived_on(T2, p, k, n, seed, doors=8, together=8, floor=.2):
    I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; M = len(p['where']); four, rooms = [], []; f = lambda a, N: a.float() if torch.is_tensor(a) else torch.zeros(N, device=DEV)
    for m in range(0, M, together):
        q = {x: v[m:m + together] for x, v in p.items()}; m_ = len(q['where']); N = m_ * n; V = lambda x: x.view(m_, n, *x.shape[1:]).float(); st = J.fresh(m_, n, opts=OP); felt = torch.zeros(N, 17, device=DEV); S = torch.zeros(doors, 7, m_, device=DEV)
        for d in range(doors):
            g = torch.Generator(device=DEV).manual_seed(seed + ord(k) + 7919 * d)
            with same(g, m_, n):
                w = I.WORLDS[k](N, g, True); w.floor = floor; w.harm = 1.; w.room = k; w.wide = n
                for t in range(64):
                    w.sense(); look, lamp, store, al = w.look.float(), f(w.lamp, N), w.store.float(), w.alive.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8, device=DEV); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(N, A); a = lg.argmax(1)
                    best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), 3, device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); pick = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, ok, pr, _ = w.step(a); pr = pr.float(); on = pr * (best < 3).float(); low, rest = (store < .5).float(), (e == 3).float()
                    S[d] += torch.stack([ok.float() * pr, pr, (pick == best).float() * on, on, rest * on, rest * on * low, on * low]).view(7, m_, n).sum(2); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
        z = S[1:].sum(0); c = lambda x: x.clamp(min=1); four.append(torch.stack([z[0] / c(z[1]), z[2] / c(z[3]), z[4] / c(z[3]), z[5] / c(z[6])])); rooms.append(S[:, 2] / c(S[:, 3]))
    return torch.cat(four, 1), torch.cat(rooms, 1)
if __name__ == '__main__':      # python ../na_check/lived_on.py KINDS LIVES SHEET BRAIN..   (from nursery)
    import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 8))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; t0 = time.time()
    if str(T2.DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    n = int(ARG[1]); f = lambda x: ' '.join('%.3f' % float(v) for v in x); th = []
    for x in ARG[3:]:
        x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); th.append(z[[int(i) for i in c[0].split(',')]] if c else z)
    th = torch.cat(th); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3)
    for k in ARG[0]: four, rooms = lived_on(T2, T2.E.named(th), k, n, int(ARG[2]), together=max(1, 8000 // n)); fr = torch.cat([T2.count(T2.E.named(th[i:i + 1]), [(k, n)], int(ARG[2]))[k] for i in range(len(th))], 1); print(f'{k}, {n} lives, sheet {ARG[2]}, {time.time() - t0:.0f} s\n   empty mind             {f(fr[1])}\n   (the same, as a check) {f(rooms[0])}\n   living on, rooms 2-8   {f(four[1])}\n   by the hand            {f(four[0])}\n   rests                  {f(four[2])}\n   2nd room               {f(rooms[1])}\n   8th room               {f(rooms[-1])}', flush=True)
