"""12-30 08:45, seat life (the lead's word of 08:40: after the day and after the night each for itself).  A child of the home program (home4.py) as she IS at one moment: her own memory, ear, belly and home, taken from a life file ; and three sets of links at that very moment: those of her birth, of her evening (before the night), of the morning (after it).
  Seven ways to live on from there, LIVES lives each:  whole | her mouth is stopped | she hears nothing | her ear's sheet found empty at every look | her memory emptied at every look | whoever comes hears one of the three names by lot | he comes for the words of her twin
  LONG looks in which nobody calls, by thirds ; then a visitor: food is put where she can have it and its name said with the lamp, every ten looks, 12 times.  Nothing is learnt but what the ear learns by living.
python as_is_home.py LIFE LINKS LIVES LONG SEED [THREADS]      LINKS: a list of brains (links.pt: evening, morning) ; from nursery, on the processor ; LOAD KIND RAW LAMP as in the run"""
import os, sys, time; LIFE, LINKS, N, LONG, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); TH = int(sys.argv[6]) if len(sys.argv) > 6 else 3; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('LOAD', 'SHARE=.25 LONG=60 SHUT=0 ONCE=1 BUSY=4')
S_ = 'WORK/'; HERE = S_ + 'life_home/'; LIFE, LINKS = (x if ':' in x else HERE + x for x in (LIFE, LINKS)); os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(TH); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0 = 1901858568, I.K, time.time(); HL.Load.RAW = os.environ.get('RAW', '1') == '1'
Z = torch.load(LIFE, map_location='cpu', weights_only=False); B = torch.load(LINKS, map_location='cpu', weights_only=False); born = {k: v.float().cpu() for k, v in J.load([Z['brain'] if os.path.exists(Z['brain']) else 'out/snap/' + os.path.basename(Z['brain'])]).items()}
P = {k: torch.cat([v] + [(b[k].float()[None] if k in b else v) for b in B]) for k, v in born.items()}; M = len(B) + 1; NAMES = (['birth', 'evening', 'morning'] + [f'brain {i}' for i in range(3, 99)])[:M]
A = os.environ.get('KIND', 'ㅏ'); i_ = 'ㅏㅑ'.index(A); CUTS = [('whole', A), ('mouth stopped', 'ㅓㅕ'[i_]), ('hears nothing', A), ('ear sheet emptied', A), ('memory emptied', A), ('any name', 'ㅐㅒ'[i_]), ("a twin's words", 'ㅡㅣ'[i_])]; C = len(CUTS); n = C * N; T = M * n
cut = torch.arange(C).repeat_interleave(N).repeat(M); her = Z['her']; f = lambda x: x.cpu().repeat(T, *[1] * (x.dim() - 1)).clone()
me = OC.Being(J, OP, P, M, n, 'cpu', SEED); me.st, me.felt = tuple(x.cpu().repeat(M, n, *[1] * (x.dim() - 2)).clone() for x in Z['st']), f(Z['felt']); me.own, me.gain = f(her['own']), f(her['gain']); me.ear = Em.Ear(T, 'cpu', raw=HL.Load.RAW, lamp=os.environ.get('LAMP', 'hers')).back({k: f(v) for k, v in her['ear'].items()}); me.deaf, me.bare, me.blank = cut == 2, cut == 3, cut == 4
g = torch.Generator().manual_seed(SEED); ws = []
for l in dict.fromkeys(l for _, l in CUTS):      # the whole home stands first: the twin's words are read from it
    c_ = [j for j, (_, x) in enumerate(CUTS) if x == l]; ix = torch.arange(T)[torch.isin(cut, torch.tensor(c_))]
    if l == A: ix = torch.cat([ix[cut[ix] == 0], ix[cut[ix] != 0]])      # life i of the twin home goes with life i of the whole one
    w = I.WORLDS[l](len(ix), g, False); w.floor, w.harm, w.room, w.wide = .2, 1., l, 1; r = lambda x: x.cpu().repeat(len(ix), *[1] * (x.dim() - 1)).clone(); w.store, w.role, w.o = r(Z['store']), r(Z['role']), r(Z['o']); w.mean, w.heard = Z['mean'].cpu()[None].repeat(len(ix), 1, 1).clone(), torch.tensor(Z['heard'])[None].repeat(len(ix), 1); w.met[:] = -1 if Z.get('met') is None else Z['met']
    for k, x in (Z.get('house') or {}).items(): hasattr(w, k) and torch.is_tensor(getattr(w, k)) and getattr(w, k).shape[1:] == x.shape[1:] and setattr(w, k, r(x))
    ws.append((ix, w))
by = lambda x: x.view(M, C, N); W = torch.zeros(3, T); cov, said, right, hung, mum, open_, lay = (torch.zeros(T) for _ in range(7))
for t in range(LONG):
    pre = [(w.role.argmin(1), w.under.gather(1, w.role.argmin(1)[:, None])[:, 0]) for _, w in ws]; L = me.look(ws)
    for (ix, w), (fd, c0) in zip(ws, pre):
        low = L.belly[ix] < .5; hung[ix] += (c0 & low).float(); mum[ix] += (c0 & low & (L.say[ix] == 0)).float(); open_[ix] += (~c0 & low).float(); lay[ix] += (~c0 & low & (L.a[ix] == 3)).float()      # hungry over a covered food, and no word ; hungry with the food open, and she chose to rest
        W[t * 3 // LONG, ix] += I.whole(w.store).float() / (LONG / 3)
        if t >= LONG // 3: s = c0 & (L.say[ix] > 0); cov[ix] += c0.float(); said[ix] += s.float(); right[ix] += (s & w.und & (w.named == fd)).float()
R = []; gq = torch.Generator().manual_seed(77)
for c in range(12):
    nw = []
    for ix, w in ws: q = (w.role.argmin(1) + 1 + torch.randint(0, 2, (len(ix),), generator=gq)) % 3; nw.append(q); w.do('feed', q); w.do('call', q); w.under, w.told = torch.zeros_like(w.under), torch.zeros_like(w.told)
    me.look(ws, polite=True); got = torch.zeros(T)
    for (ix, w), q in zip(ws, nw): got[ix] = (w.met == q).float()
    R.append(by(got).mean(2)); [me.look(ws, polite=True) for _ in range(9)]
m, late = by(W[1:].mean(0)), torch.stack(R[1:]).mean(0); m3 = [by(x).mean(2) for x in W]; se = m.std(2) / N ** .5; q = lambda a, b: by(a).sum(2) / by(b).sum(2).clamp(min=1)
print(f"{time.strftime('%F %T')} | {LIFE.split('life_home/')[-1]} at look {Z['looks']} | {N} lives from that moment, {LONG} looks, then 12 calls | {os.environ['LOAD']} | dice {SEED} | {time.time() - t0:.0f} s"); print(f"{'':28s} | wholeness by thirds | from a third on (+-) | what the cut costs | while the food is covered: says something, and it is the food | hungry over a covered food and silent | hungry, the food open, and she rests | a visitor: the first call, the later ones")
for b in range(M):
    for c in range(C): print(f"{NAMES[b]:8s} {CUTS[c][0]:19s} | {' '.join('%.2f' % float(x[b, c]) for x in m3)} | {float(m[b, c].mean()):.3f} (+-{float(se[b, c]):.3f}) | {float(m[b, c].mean() - m[b, 0].mean()):+.2f} | {float(q(said, cov)[b, c]):.2f} {float(q(right, said)[b, c]):.2f} | {float(q(mum, hung)[b, c]):.2f} | {float(q(lay, open_)[b, c]):.2f} | {float(R[0][b, c]):.2f} {float(late[b, c]):.2f}", flush=True)
