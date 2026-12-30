"""unsure.py LIVES KINDS   (seat 기억, 12-30 09:45)   No brain, processor.   HOW FAST SHOULD A MEMORY WRITE?   Today every voice of the board writes a share of the surprise that her core names for the whole look (.4 in the stairs, .8 in w, 1.0 in childhood), however often it has met the thing.
Here the same ten voices (plain_5.patches: the real looks, places, lamp, sounds), hands known, one number foreseen (what the touch will give), the best foretellers loudest (sharp .3, .98 a look: hers).  Only the law of writing differs:
   share x     x of the surprise, always
   unsure k    each voice keeps how sure it is of every direction of what it hears (Kalman 1960 ; in animals Dayan & Kakade 2000, Pearce & Hall 1980: what is well known is changed little, what is new is written at once) ; k: how much is unknown at birth, against the noise of one touch
   adding x    what is foreseen is the SUM of the ten, and every voice is mended by what all of them TOGETHER missed (Rescorla & Wagner 1972), x of it at one touch shared out evenly
   adding+ x   the same, but a voice that has foreseen well by itself is louder in the sum and is mended more (attention learnt: Mackintosh 1975, Kruschke 2001): its share is its trust
   half x      a vote as now, and a second set of the same ten that adds up what the vote missed (the lead's 'base', 09:14)
Right: had she to take one of the three, looks 33-64.   REST: she rests when nothing looks better than nought, at nine looks out of ten."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 3))); torch.set_grad_enabled(False); A, D, K = I.A, J.D, J.K; N, KINDS = int(ARG[0]), ARG[1]; CUT, PC, V = J.CUT, J.PC, J.VP; fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N); r_ = torch.arange(N); assert not set(KINDS) & set('CESlzc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲')
def live(k, how, x, sharp=.3, rest=False, only=None, temp=.3, fade=1.):
    w = I.WORLDS[k](N, torch.Generator().manual_seed(515190 + ord(k)), True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; g = torch.Generator().manual_seed(3); W = [torch.zeros(N, c) for c in PC]; P = [torch.eye(c).expand(N, c, c).clone() * x for c in PC] if how == 'unsure' else None; Fe = torch.zeros(N, V); echo = torch.zeros(N, 8); hit = tot = lay = 0.; use = torch.tensor([0. if only is None or y in only else 1e9 for y in J.PAT]); W2 = [torch.zeros(N, c) for c in PC]
    for t in range(64):
        w.sense(); look = w.look.float().view(N, K, D); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = fl(w.lamp)[:, None]; e3 = torch.eye(K); f = torch.stack([J.patches(look[None, :, j], e3[j].expand(1, N, K), torch.zeros(1, N, 1), lamp[None], snd[None], echo[None], snd[None])[0] for j in range(K)], 1)      # N 3 cells
        y = torch.stack([(f[..., CUT[v]:CUT[v + 1]] * W[v][:, None]).sum(2) for v in range(V)], 2); b = (-sharp * Fe - use).softmax(1); y2 = torch.stack([(f[..., CUT[v]:CUT[v + 1]] * W2[v][:, None]).sum(2) for v in range(V)], 2); s = (y * b[:, None]).sum(2) if how in ('share', 'unsure') else y2.sum(2) if how == 'adding' else (y2 * b[:, None] * V).sum(2) if how == 'adding+' else (y * b[:, None]).sum(2) + y2.sum(2); best = w.best.clone(); wire = w.wire.clone() if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A).expand(N, A); on = (best < 3).float()
        z = torch.multinomial((s / temp).softmax(1), 1, generator=g)[:, 0]; idle = (s.amax(1) < 0) & (torch.rand(N, generator=g) < .9) if rest else torch.zeros(N, dtype=torch.bool); a = (wire == z[:, None]).float().argmax(1); a = torch.where(idle, (wire == 3).float().argmax(1), a); r, e, ok, pr, _ = w.step(a); u = on * pr.float()
        hit, tot, lay = hit + ((s + 1e-5 * torch.rand(N, K, generator=g)).argmax(1) == best).float().mul(u).sum(), tot + u.sum(), lay + (idle.float() * u).sum(); got = (w.savour if hasattr(w, 'savour') else r).float() * 10; did = (e < 3) & w.alive.bool() if torch.is_tensor(w.alive) else (e < 3); d = did.float(); ph = f[r_, e.clamp(max=2)]; er = (got[:, None] - y[r_, e.clamp(max=2)]) * d[:, None]; Fe = torch.where(did[:, None], .98 * Fe + er ** 2, Fe)
        miss = (got - s[r_, e.clamp(max=2)]) * d; gate = torch.full((N, V), 1 / V) if how != 'adding+' else b * V / (b * V).square().sum(1, keepdim=True)
        for v in range(V):
            q = ph[:, CUT[v]:CUT[v + 1]]
            if how in ('adding', 'adding+', 'half'): W2[v] += x * (gate[:, v] * miss)[:, None] * q
            if how == 'adding+' or how == 'adding': W[v] += .4 * er[:, v:v + 1] * q
            elif how in ('share', 'half'): W[v] += (.4 if how == 'half' else x) * er[:, v:v + 1] * q
            else: pq = torch.einsum('nij,nj->ni', P[v], q); kg = pq / (1 + (q * pq).sum(1, keepdim=True)) * d[:, None]; W[v] += kg * er[:, v:v + 1]; P[v] -= kg[:, :, None] * pq[:, None]; P[v] = P[v] / fade if fade < 1 else P[v]
        echo = snd
    return float(hit / tot), float(lay / tot)
if __name__ == '__main__':
    t0 = time.time(); print('lives', N, '| kinds', KINDS, flush=True); FORMS = [(a, float(b)) for a, b in (z.split(':') for z in os.environ.get('LAWS', 'share:.4,share:.8,unsure:1,adding:.4,adding:.8,adding:1.2,adding+:.4,adding+:.8,half:.4,half:.8').split(','))]
    for rest in (False, True)[:int(os.environ.get('RESTS', 2))]:
        for how, x in FORMS: v = [live(k, how, x, rest=rest) for k in KINDS]; print(f'{"rests when nothing looks good" if rest else "never rests":30s} {how:6s} {x:5.1f} | ' + ' '.join(f'{k} {a:.3f}' for k, (a, b) in zip(KINDS, v)) + (' | rests ' + ' '.join(f'{b:.2f}' for a, b in v) if rest else '') + f'  ({time.time() - t0:.0f} s)', flush=True)
