"""seat life, 12-30 05:00.  Processor only.  Why does coming-when-called wear out at home?  What a heard name does to the hand, in the child as it is and in copies that lived.
At every look of a life at home ('^') the same mind is asked four times: as it hears it now (the name of what it has just touched, no lamp), hearing nothing, and called (lamp and voice) by the name of each of the two things it has NOT just touched.
  dry: it has just touched something and got no food from it.  again|name, again|silent: how likely it touches the same thing again.  If the first is larger, a name pulls towards the thing even where that costs food: the home then teaches it not to follow names
  fed: the same, when what it touched has just fed it
  call: how much more likely it goes to the called thing than when nothing is heard (0: the name is not used at all)
  in a world of names it has never heard ('$', newborn memory, called whenever food has moved): right at once
python cause.py TAG PART LIVES LOOKS SEED"""
import sys, os, time; TAG, PART, N, T, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', HERE + '/rooms']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, home_more, home_ways
torch.set_num_threads(int(os.environ.get('THREADS', 4))); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P0 = J.load([Z['brain']]); t0 = time.time()
B = torch.load(f'{HERE}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = ['as it is'] + list(torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); P = {k: torch.cat([P0[k].float()] + [(b[k] if k in b else P0[k][0]).float()[None] for b in B]) for k in P0}; n = M * N; ev = lambda x: x.view(M, N, *x.shape[1:]).float(); by = lambda x: x.float().view(M, N).sum(1); i_ = torch.arange(n)
w = I.WORLDS['^'](n, torch.Generator().manual_seed(SEED), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(n, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(n, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(n, 1); st = tuple(x.repeat(M, N, *[1] * (x.dim() - 2)) for x in Z['st']); felt = Z['felt'].repeat(n, 1); g = torch.Generator().manual_seed(SEED + 1)
S = {k: torch.zeros(M) for k in ('dry', 'dry_name', 'dry_silent', 'fed', 'fed_name', 'fed_silent', 'c', 'c_to', 'c_silent', 'ch', 'ch_to', 'food', 'dn', 'ds')}; ate = torch.zeros(n, dtype=torch.bool)
def ask(snd, lamp): lg, _, _, s2 = J.beat(P, ev(w.look), ev(w.store), ev(lamp), ev(snd), ev(felt), st, OP); return lg.reshape(n, 4).softmax(1), s2
for t in range(T):
    w.sense(); lk = w.look.clone(); z8, z1 = torch.zeros(n, 8), torch.zeros(n); heard = w.sound.float() if torch.is_tensor(w.sound) else z8; p, s2 = ask(heard, w.lamp.float()); at = lambda q, th: (q[:, :3] * (w.o == th[:, None]).float()).sum(1)
    if t % 3 == 0:
        q, _ = ask(z8, z1); m = w.met; on = m >= 0; dry, fed = (on & ~ate).float(), (on & ate).float(); k_ = m.clamp(min=0); S['dry'] += by(dry); S['fed'] += by(fed); S['dry_name'] += by(dry * at(p, k_)); S['dry_silent'] += by(dry * at(q, k_)); S['fed_name'] += by(fed * at(p, k_)); S['fed_silent'] += by(fed * at(q, k_)); food = w.role.argmin(1); S['dn'] += by(dry * at(p, food)); S['ds'] += by(dry * at(q, food))
        for r in (1, 2):
            th = (k_ + r) % 3; mean, hd = w.mean.clone(), w.heard.clone(); s_ = w.ear(th, w.ri(9, n)); w.mean, w.heard = mean, hd; c, _ = ask(s_, torch.ones(n)); S['c'] += by(on.float()); S['c_to'] += by(on.float() * at(c, th)); S['c_silent'] += by(on.float() * at(q, th))
    a = torch.multinomial(p, 1, generator=g)[:, 0]; st = s2; f0 = w.role.argmin(1); r_, e, *_ = w.step(a); ate = (w.met == f0) & (w.met >= 0); S['food'] += by(ate); felt = J.felt_of(lk, e, a, w.savour if hasattr(w, 'savour') else r_, torch.ones(n))
w = I.WORLDS['$'](n, torch.Generator().manual_seed(SEED + 5), True); w.floor, w.harm = .2, 1.; st, felt = J.fresh(M, N, opts=OP), torch.zeros(n, 17); R = torch.zeros(4, M)
for t in range(120):
    w.sense(); lamp = w.lamp > 0; food = w.role.argmin(1); lk = w.look.clone(); lg, _, _, st = J.beat(P, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); a = lg.reshape(n, 4).argmax(1); e = w.step(a)[1]; felt = J.felt_of(lk, e, a, w.savour, torch.ones(n))
    if t > 24: R[0] += by(lamp); R[1] += by(lamp & (w.met == food)); R[2] += by(~lamp); R[3] += by(~lamp & (w.met == food))
d = lambda a, b: S[a] / S[b].clamp(min=1); print(time.strftime('%F %T'), TAG, 'part', PART, '|', N, 'lives a brain,', T, 'looks'); print(f"{'':30s} | on food | dry: again|name again|silent, finds food|name |silent | fed: again|name |silent | called: goes there |silent, gain | names never heard: called right at once (others)")
for m, a in enumerate(arms): print(f"{a:30s} | {float(S['food'][m]) / N / T:.2f} | {float(d('dry_name', 'dry')[m]):.3f} {float(d('dry_silent', 'dry')[m]):.3f}, {float(d('dn', 'dry')[m]):.3f} {float(d('ds', 'dry')[m]):.3f} | {float(d('fed_name', 'fed')[m]):.3f} {float(d('fed_silent', 'fed')[m]):.3f} | {float(d('c_to', 'c')[m]):.2f} {float(d('c_silent', 'c')[m]):.2f} {float(d('c_to', 'c')[m] - d('c_silent', 'c')[m]):+.2f} | {float(R[1, m] / R[0, m].clamp(min=1)):.2f} ({float(R[3, m] / R[2, m]):.2f})")
print(f'{time.time() - t0:.0f} s')
