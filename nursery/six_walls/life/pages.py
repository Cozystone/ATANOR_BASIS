"""pages.py (12-30 11:50, seat life ; na's question of 11:21): A PAGE WRITTEN YESTERDAY, CAN IT BE READ TODAY?  His place organ lays down the fast memory as it last stood in a place and gives it back when she comes again.  A day and a night change her links ; are the pages written with yesterday's links still of use to today's?
  python pages.py LIVES SEED ROOMS  OLD:NEW[,OLD:NEW..]        OLD, NEW: four brains each with + between them, FILE#row@birth or a birth ; from nursery, on the processor
  In a childhood room she lives 64 looks (the hand is NEW's own).  Along the same looks, touches and tastes the fast memory is written twice: with the old links and with the new.  At every look of the second half she is asked once: if she had to touch one of the three, is it the best?  (knows, as two_counts.py), read always with the NEW links, the thought always her own, the sheets and the bank
      new    as written with the new links        old    as written with the old ones        none    empty        other   as written with the new links in another life of the same room (a page that says nothing of this place)
  what a page is worth = new less none ; what is left of it a day later = (old less none) / (new less none)"""
import os, sys, time; AV = sys.argv[1:]; n, SEED, ROOMS, PAIRS = int(AV[0]), int(AV[1]), AV[2], AV[3].split(','); os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, roomE_on; OP, K, A, DEV, KEPT, t0 = 1901858568, I.K, I.K + 1, I.DEV, {}, time.time(); T = 64
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
def four(s): b = s.split('+'); return {k: torch.cat([brain(x)[k] for x in b]).to(DEV) for k in brain(b[0])}, len(b)
def beat(p, st, look, store, lamp, snd, felt): return J.beat(p, look, store, lamp, snd, felt, st, OP)
MEM = (1, 4, 5)      # the sheets, the bank and what the bank has of this moment ; 0 is the thought, 2 the look before
for pair in PAIRS:
    (old, M), (new, M2) = (four(x) for x in pair.split(':')); assert M == M2; way = torch.stack([(new[k] - old[k]).flatten(1).square().sum(1) for k in new]).sum(0).sqrt(); R = {}
    for k in ROOMS:
        N = M * n; g = torch.Generator(device=DEV).manual_seed(SEED + ord(k)); w = I.WORLDS[k](N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, n; V = lambda x: x.view(M, n, *x.shape[1:]).float(); a_, b_ = J.fresh(M, n, opts=OP), J.fresh(M, n, opts=OP); zero = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17, device=DEV); S = torch.zeros(5, M); turn = torch.roll(torch.arange(n), 1)
        for t in range(T):
            w.sense(); w.lived = w.alive; f = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N, device=DEV); look, lamp, store, al = w.look.float(), f(w.lamp), w.store.float(), w.alive.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8, device=DEV); q = [V(x) for x in (look, store, lamp, snd, felt)]
            lg, _, _, b2 = beat(new, b_, *q); lg = lg.reshape(N, A); _, _, _, a2 = beat(old, a_, *q); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), 3, device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); say = lambda l: (W.gather(1, l.reshape(N, A).masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0] == best).float(); got = [say(lg)]
            if t >= T // 2:
                for mem in (a_, zero, tuple(x[:, turn] for x in b_)): got.append(say(beat(new, tuple(mem[j] if j in MEM else b_[j] for j in range(len(b_))), *q)[0]))
            a = lg.argmax(1); r, e, ok, pr, _ = w.step(a); on = pr.float() * (best < 3).float()
            if t >= T // 2: S += torch.stack([(x * on).view(M, n).sum(1) for x in got] + [on.view(M, n).sum(1)])
            felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al); a_, b_ = a2, b2
        R[k] = S[:4] / S[4].clamp(min=1); print(f"   {k} new {' '.join('%.2f' % x for x in R[k][0])} | old {' '.join('%.2f' % x for x in R[k][1])} | none {' '.join('%.2f' % x for x in R[k][2])} | other {' '.join('%.2f' % x for x in R[k][3])}", flush=True)
    m = torch.stack(list(R.values())).mean(0); worth = m[0] - m[2]; f = lambda x: ' '.join('%.3f' % v for v in x.tolist()); big = [k for k in R if float((R[k][0] - R[k][2]).mean()) > .15]; mb = torch.stack([R[k] for k in big]).mean(0) if big else m
    print(f"{pair[:150]}\n  the links have moved {' '.join('%.2f' % x for x in way)} | {len(R)} rooms, {n} lives: new {f(m[0])} | old {f(m[1])} | none {f(m[2])} | another life's {f(m[3])} | a page is worth {f(worth)} | left of it {' '.join('%.2f' % x for x in ((m[1] - m[2]) / worth))} || the {len(big)} rooms where it is worth over .15 ({''.join(big)}): left {' '.join('%.2f' % x for x in ((mb[1] - mb[2]) / (mb[0] - mb[2])))}   {time.time() - t0:.0f} s", flush=True)
