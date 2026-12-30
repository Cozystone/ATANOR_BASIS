"""gaps.py (12-30 10:55, seat life ; maker's question: does she not know, or can she not hold it?)   Frozen links, the houses of the school, her own hand.
  python gaps.py BRAIN[,BRAIN..] LIVES LOOKS SEED       MOVE, LOAD, HARM, EQB as in many_homes.py
  At every glass but the first of a house: how many looks lie between the last glass that opened by the law and her first act after her hand has slid off the new one ; and is that first act what this house asks for.  Every law weighs the same ; what she does anyway is told beside it: TELLS = right less the chance to do that same thing in the other houses."""
import os, sys, time; AV = sys.argv[1:]; BR, N, TT, SEED = AV[0].split(','), *(int(x) for x in AV[1:4]); os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, DEV = 1901858568, I.K, time.time(), I.DEV; HL.Load.RAW = True; KEPT = {}
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M = len(BR); n = M * N; EQB = float(os.environ.get('EQB', .5)); links = {k: torch.cat([brain(b)[k] for b in BR]) for k in brain(BR[0])}; me = OC.Being(J, OP, links, M, N, DEV, SEED); me.ear = Em.Ear(n, me.dev, raw=True, lamp='hers'); g = torch.Generator().manual_seed(SEED); ix = torch.arange(n); w = HM.Move(n, g, False); w.floor, w.harm, w.room, w.wide = .2, float(os.environ.get('HARM', 1)), 'ㅸ', 1; m_ = len(w.table); w.live((torch.arange(n) % m_)); keep7, keep11 = w.num[:, 7].clone(), w.num[:, 11].clone(); w.num[:, 7] = 0; w.num[:, 11] = 0
for _ in range(128): me.look([(ix, w)])
w.num[:, 7], w.num[:, 11] = keep7, keep11; known = torch.zeros(n, dtype=torch.bool); since = torch.full((n,), -1); done = torch.full((n,), -1); EV = []
for t in range(TT):
    cov, sh, op = w.under.any(1), w.shuts.clone(), w.opens.clone(); L = me.look([(ix, w)]); a = L.a; slid = cov & (a < K) & (w.met < 0); new = known & cov & (done != sh) & (since >= 0) & (sh > 1); c = torch.where(slid, 0, torch.where(a == K, 1, 2))
    if new.any(): q = new.nonzero()[:, 0]; EV.append(torch.stack([q // N, w.num[q, 0].long(), since[q], c[q]], 1))
    done = torch.where(known & cov, sh, done); known = (known | slid) & cov & (w.shuts == sh) & w.under.any(1); since = torch.where(w.opens > op, 0, torch.where(since >= 0, since + 1, since)); w.store = torch.where(w.shuts > sh, torch.full_like(w.store, EQB), w.store)
E = torch.cat(EV); CL = {1: 0, 3: 1, 4: 2}; BIN = ((0, 2), (3, 5), (6, 8), (9, 15), (16, 10 ** 6)); print(f"{time.strftime('%F %T')} | {N} lives, {TT} looks | MOVE {os.environ.get('MOVE')} | LOAD {os.environ.get('LOAD')} | dice {SEED} | {time.time() - t0:.0f} s"); print('brain | looks between the last glass that opened and the first act at the next: share of all the glasses ; TELLS (how many acts)')
for b, name in enumerate(BR):
    out = []
    for lo, hi in BIN:
        q = E[(E[:, 0] == b) & (E[:, 2] >= lo) & (E[:, 2] <= hi)]; tl = []
        for law, cl in CL.items(): p = q[q[:, 1] == law]; o = q[q[:, 1] != law]; tl.append(float((p[:, 3] == cl).float().mean() - (o[:, 3] == cl).float().mean()) if len(p) > 9 and len(o) > 9 else float('nan'))
        out.append(f"{lo}-{hi if hi < 10 ** 5 else ''}: {len(q) / max(1, int((E[:, 0] == b).sum())):.2f} ; {sum(tl) / 3:+.2f} ({' '.join('%+.2f' % x for x in tl)}; {len(q)})")
    print(f'{name:24s} | ' + ' | '.join(out), flush=True)
