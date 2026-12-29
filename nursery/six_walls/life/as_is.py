"""12-30 07:25, seat life.  Each copy of a learner as it IS at the end of a part: its own links, its own memory, ear, belly and home (TAG_state.pt), many lives from that one moment, by one_child.Being.look.  Nothing is learnt here but what the ear learns by living.
  WARM looks in which nobody calls ; then a visitor: food is put to another thing, where she can have it, and its name said with the lamp, every ten looks, CALLS times.  He knows nothing of glasses.  From his first word on she does what she leans to most.
  Read: wholeness while nobody calls | comes at once at the FIRST call, and at the later ones, belly as it is | the same at a belly of .3 | how many of the misses were rests
  'links of birth': the same life at the same moment, only the links put back to those it was born with: is it the links or the memory?
python as_is.py TAG PART LIVES WARM SEED [THREADS]      from nursery ; processor, CARD=1: on the card ; RAW=1 LAMP=hers as in the run"""
import os, sys, time; TAG, PART, N, WARM, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); TH = int(sys.argv[6]) if len(sys.argv) > 6 else 3; CARD = os.environ.get('CARD') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; HERE = S_ + 'life_home/'
for x_ in open(HERE + TAG + '.set', encoding='utf-8').read().split('\n') if os.path.exists(HERE + TAG + '.set') else []:      # the same home and ear as the run had
    if x_.split('=', 1)[0] in ('LOAD', 'RAW', 'LAMP', 'PER'): os.environ[x_.split('=', 1)[0]] = x_.split('=', 1)[1]
os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(TH); CARD and torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); DEV, OP, K = I.DEV, 1901858568, I.K; RAW = os.environ.get('RAW') == '1'; HL.Load.RAW = RAW; PER = int(os.environ.get('PER', 100)); t0 = time.time()
Q = torch.load(HERE + TAG + (f'_state_{PART}.pt' if os.path.exists(HERE + TAG + f'_state_{PART}.pt') else '_state.pt'), map_location='cpu', weights_only=False); assert int(Q['part']) == PART, (Q['part'], PART); her, B = Q['her'], torch.load(f"{HERE}{TAG}/{os.environ.get('FILE', f'd{PART}.pt')}", map_location='cpu', weights_only=False); arms = list(torch.load(f'{HERE}{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); births = os.environ.get('BORNOF', '4286,4283,4284,4285').split(','); P0 = [{k: v.float().cpu() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt']).items()} for b in births]; of = [m * len(births) // M for m in range(M)]
miss = [k for k in P0[0] if k not in B[0]]; miss and print('links that the run does not keep, taken from birth:', miss)
P = {k: torch.cat([torch.stack([(B[m][k] if k in B[m] else P0[of[m]][k][0]).float() for m in range(M)]), torch.stack([P0[of[m]][k][0] for m in range(M)])]).to(DEV) for k in P0[0]}; MM, n = 2 * M, 2 * M * N; rep = lambda x: x.repeat_interleave(N, 0).repeat(2, *[1] * (x.dim() - 1)).to(DEV)      # rows: copy 1's lives, copy 2's .., then the same with the links of birth
CO = torch.arange(M).repeat_interleave(N).repeat(2)
def wake(seed):
    g = torch.Generator(device=DEV).manual_seed(seed); me = OC.Being(J, OP, P, MM, N, str(DEV), seed); me.st = tuple(x.expand(M, N, *x.shape[2:]).repeat(2, *[1] * (x.dim() - 1)).to(DEV).clone() for x in her['st']); me.felt, me.own, me.gain = (rep(her[k]) for k in ('felt', 'own', 'gain')); me.ear = Em.Ear(n, DEV, raw=RAW, lamp=os.environ.get('LAMP', 'ours')).back({k: rep(v) for k, v in her['ear'].items()}); ws = []; k_ = [a.split('/')[0][min((PART - 1) // PER, len(a.split('/')[0]) - 1)] for a in arms]
    for l in sorted(set(k_)):
        ix = torch.tensor([i for i, c in enumerate(CO.tolist()) if k_[c] == l]); w = I.WORLDS[l](len(ix), g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., l, 1, Q['store'][CO[ix]].to(DEV).clone(); name = type(w).__name__
        for x in w.KEEP:
            v = Q['homes'][name, 0 if (name, 0) in Q['homes'] else next(j for t_, j in Q['homes'] if t_ == name)].get(x)
            if v is not None and hasattr(w, x): setattr(w, x, torch.stack([Q['homes'][name, int(c)][x] for c in CO[ix]]).to(DEV).clone())
        ws.append((ix.to(DEV), w))
    return me, ws
by = lambda x: x.view(2, M, N).float().mean(2).cpu()
def life(low, calls):
    me, ws = wake(SEED); W = torch.zeros(n, device=DEV); gq = torch.Generator().manual_seed(77); R, Z = [], []
    for t in range(WARM):
        me.look(ws)
        for ix, w in ws: W[ix] += I.whole(w.store).float() / WARM
    for c in range(calls):
        got, lay = torch.zeros(n, device=DEV), torch.zeros(n, device=DEV); nw = {}
        for j, (ix, w) in enumerate(ws): f = nw[j] = (w.role.argmin(1) + 1 + torch.randint(0, 2, (len(ix),), generator=gq).to(DEV)) % 3; w.do('feed', f); w.do('call', f); w.under, w.told = torch.zeros_like(w.under), torch.zeros_like(w.told); w.store = torch.full_like(w.store, .3) if low else w.store
        me.look(ws, polite=True)
        for j, (ix, w) in enumerate(ws): got[ix], lay[ix] = (w.met == nw[j]).float(), (w.met < 0).float()
        R.append(by(got)); Z.append(by(lay)); [me.look(ws, polite=True) for _ in range(9)]
    return by(W), R[0], torch.stack(R[1:]).mean(0), Z[0], torch.stack(Z[1:]).mean(0)
CALLS = int(os.environ.get('CALLS', 12)); a, h = life(False, CALLS), life(True, CALLS); f = lambda *x: ' '.join('%.2f' % float(v) for v in x)
print(time.strftime('%F %T'), TAG, 'part', PART, '|', N, 'lives from the moment of each copy |', WARM, 'looks without a call, then', CALLS, 'calls |', os.environ.get('LOAD', ''), '| raw' if RAW else '| word numbers', '| dice', SEED, f'| {time.time() - t0:.0f} s'); print(f"{'':44s} | wholeness, nobody calls | first call, later ones (of the misses it lay still) | hungry: the same || the same life with the links of birth")
for m in range(M): print(f"{m + 1:2d} {births[of[m]]} {arms[m]:36s} | " + ' || '.join(f"{float(a[0][q, m]):.3f} | {f(a[1][q, m], a[2][q, m])} ({f(a[3][q, m] / (1 - a[1][q, m]).clamp(min=1e-6), a[4][q, m] / (1 - a[2][q, m]).clamp(min=1e-6))}) | {f(h[1][q, m], h[2][q, m])}" for q in (0, 1)), flush=True)
for b, x in enumerate(births): i = [m for m in range(M) if of[m] == b]; print(f"   mean of {x:28s} | " + ' || '.join(f"{float(a[0][q, i].mean()):.3f} | {f(a[1][q, i].mean(), a[2][q, i].mean())} | {f(h[1][q, i].mean(), h[2][q, i].mean())}" for q in (0, 1)), flush=True)
