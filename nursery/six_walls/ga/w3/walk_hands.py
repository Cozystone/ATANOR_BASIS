"""walk_hands.py (ga, 12-30 10:05): BREAKING na's moving ruler (na_check/walk_homes.py, walk_read.py, move_line.txt) WITH HANDS THAT HAVE NO MEMORY OF THE HOUSE.   His class Walk, his houses, his way of counting, word for word ; in the place of the brain a hand.   It is told which thing feeds ; that a glass stands it learns only from sliding off.
   always:P    at every look, P of the time: says the name of what feeds and reaches for it ; else rests      (nothing of the house in it: the ruler must read 0)
   fed:TH      reaches and names while the belly is above TH, below it lies down                 (it has no memory: its belly is all it carries)
   hungry:TH   reaches and names while the belly is below TH, above it rests                     (what our children do: full, they do not touch)
   soft:A:B    the chance to reach and name goes from A (belly empty, .2) to B (belly full) in a straight line
   tired:K     a count of slips that fades (tau 60 looks) ; reaches with chance 1 / (1 + K * count)                         (knows only 'I have slid off a lot lately')
   paid        a running worth of reaching (fed 1, slid 0 ; it moves by .3 of the difference): reaches with that chance, never less than .1       (the lead's by-way: knows what fed it, not how a glass opens)
   last        begins with what opened the last one: insisting, or keeping away 8 looks ; then the other          (one slot of memory: the true use of the house)
   EQ=1        at the moment a glass falls every belly is set to .5 : what the belly carries from glass to glass is cut
   python walk_hands.py HANDS,.. LIVES HOUSES STAY SEED      MOVE, LOAD as in walk_homes.py"""
import os, sys, time; AV = sys.argv[1:]; HANDS, N, HN, STAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:5]); EQ = os.environ.get('EQ', '1') == '1'; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; S_ = 'WORK/'; HERE = S_ + 'life_home/'; txt = open(S_ + 'na_check/walk_homes.py', encoding='utf-8').read(); os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'na_check/exam_rooms', HERE + 'rooms', HERE]; sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import torch; torch.set_num_threads(2); torch.set_grad_enabled(False); import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC; K, t0, DEV, G = I.K, time.time(), I.DEV, 40; HL.Load.RAW = True
c0 = txt.index('class Walk(HM.Move):'); c1 = txt.index('def brain(x):'); exec(txt[c0:c1])
W2 = Walk      # since 10:15 his own class sets every belly to one half when a glass falls (EQ=0: not)
M = len(HANDS); n = 2 * N; T = M * n; g = torch.Generator().manual_seed(SEED); ix = torch.arange(T); dealt = ix % n >= N; HS = HM.Move.HOUSES.split(','); act = torch.tensor([HM.house(x)[0] + 10 * (HM.house(x)[2] + 1) for x in HS]); store = torch.full((T,), .5); last = torch.full((N,), -1); who = ix // n
def enter(h, glass=True):
    w = W2(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.dealt[:] = dealt; w.live(h); w.store = store.clone()
    if not glass: w.num[:, 7] = 0.
    return w
cnt, worth, nap, best, kind, left, know = torch.zeros(T), torch.full((T,), .5), torch.zeros(T), torch.zeros(T, dtype=torch.long), torch.zeros(T, dtype=torch.long), torch.zeros(T, dtype=torch.long), torch.zeros(T, dtype=torch.bool); gh = torch.Generator().manual_seed(SEED + 1)
def look(w):      # one look of every hand
    global cnt, worth, best, kind, left, know, after, nap
    w.sense(); food = w.role.argmin(1); pos = (w.o == food[:, None]).float().argmax(1); b = w.store.float(); u = torch.rand(T, generator=gh); go = torch.zeros(T, dtype=torch.bool); v = torch.rand(T, generator=gh)
    for m, h in enumerate(HANDS):
        z = who == m; k, *q = h.split(':'); q = [float(x) for x in q]
        if k == 'always': go |= z & (u < q[0])
        if k == 'fed': go |= z & (b > q[0])
        if k == 'hungry': go |= z & (b < q[0])
        if k == 'soft': go |= z & (u < q[0] + (q[1] - q[0]) * (b - .2) / .8)
        if k == 'step': go |= z & (u < torch.where(b < q[2], q[0], q[1]))      # step:A:B:TH  chance A below the belly TH, B above
        if k == 'nap': go |= z & (nap <= 0)      # nap:R  lies down R looks after every meal, then insists for ever
        if k == 'tired': go |= z & (u < 1 / (1 + q[0] * cnt))
        if k == 'paid': go |= z & (u < worth.clamp(min=.1))
        if k == 'last': go |= z & (~know | (kind == 0))      # before it has slid it reaches ; then its plan: 0 insist (5 looks), 1 keep away (8 looks)
    a = torch.where(go, pos, torch.full_like(pos, K)); cov = w.under[ix, food]; nm = w.names()[ix, food]; b0 = w.shuts.clone(); w.hear(go.float(), nm * go[:, None].float()); cov2 = w.under[ix, food]; w.step(a); slip = go & cov2; ate = go & (w.met == food); new = w.shuts > b0; opened = cov & ~w.under[ix, food] & ~new
    ln_ = torch.tensor([float(h.split(':')[1]) if h[:3] == 'nap' else 0. for h in HANDS])[who]; nap = torch.where(ate, ln_, nap - 1)
    cnt = cnt * (1 - 1 / 60) + slip.float(); worth = torch.where(go, worth + .3 * (ate.float() - worth), worth)
    for m, h in enumerate(HANDS):
        if h.split(':')[0] == 'last':      # one slot: what opened the last one.  It finds out by eating: at the first reach after keeping away, it was the keeping away
            z = who == m; best = torch.where(z & ate & know, ((kind == 0) & (left == 5) & after).long(), best); know = know & ~(z & ate); first = z & slip & ~know; know = know | first; on = z & know & ~first; kind = torch.where(first, best, kind); left = torch.where(first, torch.where(best == 0, 4, 8), torch.where(on, left - 1, left)); flip = on & (left <= 0); after = torch.where(flip, kind == 1, after); kind = torch.where(flip, 1 - kind, kind); left = torch.where(flip, torch.where(kind == 0, 5, 8), left)
    return slip
after = torch.zeros(T, dtype=torch.bool); look2 = look
OUT = []; w = enter(torch.zeros(T, dtype=torch.long), False)
for _ in range(100): look2(w)
store = w.store.float()
for k in range(HN):
    r = torch.rand(N, len(HS), generator=g); r = torch.where(act[None] == last[:, None], r - 1., r) if len(act.unique()) > 1 else r; h = r.argmax(1); last = act[h]; w = enter(h.repeat(2 * M)); W_, S1 = torch.zeros(4, T), torch.zeros(T)
    for t in range(STAY): look2(w); W_[t * 4 // STAY] += I.whole(w.store).float() * 4 / STAY
    store = w.store.float(); OUT.append({x: v.cpu() for x, v in dict(whole=W_, say=S1, wait=w.wait1, stood=w.stood, which=w.which, own=w.own, shuts=w.shuts, opens=w.opens, house=w.house, hands=w.hands).items()})
f = S_ + f'ga_wall3/walk_hands_{os.getpid()}.pt'; torch.save(dict(brains=HANDS, lives=N, stay=STAY, seed=SEED, act=act, out=OUT), f); print(f"{N} lives a hand and kind, {HN} houses of {STAY} looks: {','.join(HS)} | LOAD {os.environ.get('LOAD', '')} | EQ {int(EQ)} | dice {SEED} | {time.time() - t0:.0f} s", flush=True)
import subprocess; print(subprocess.run([sys.executable, '-X', 'utf8', '-B', S_ + 'na_check/walk_read.py', f, '1'], capture_output=True, text=True, encoding='utf-8').stdout); os.remove(f)
