"""What of the room before misleads her in the next one, and can she put it down by herself?  (12-30 08:05, seat na ; the lead, 07:56: in w a life that goes on knows .52, a mind emptied at every door .61 - .64)
   Uncut lives in one kind of room: visits of 64 looks, every visit another room of the kind ; nothing is learnt ; the belly always goes on (floor .2).  Every arm lives in the very same rooms.   Read: had to take one of the three, at the looks the exam asks about (t >= 24), and at looks 1-8, 9-24.
   ARMS   life        everything is carried through the door
          new         the whole mind is made new at the door (somebody tells her)
          hand        only what she knows of her hands is made new at the door            -hand   everything else is
          core sheets board reck     only that part is made new at the door:  the thought and the last look | old sheet + sixteen sheets | what lies on the board | the reckoning (whom to trust, how late)
          go          nobody tells her: when her hand goes elsewhere than she had LEARNT, she doubts all she has learnt of her hands, as much as she had been sure of the wrong thing (08:12: at first she also doubted when only what she was born believing was wrong, 'hands go straight' ; then every act tried for the first time wiped out what the others had just taught: .36 against .62)
          once        as much as she was wrong about this act she takes what she saw for the truth at once (Pearce & Hall 1980: the more surprised, the faster one learns) ; nothing else is put down
          go2         both
          door        nobody tells her: she notices the door herself (own_door.py) and puts down the thought, the last look, the sheets, the board and the hands
          a+b         any of these together
   CPU=1 .. python ../na_check/carry.py KINDS LIVES VISITS SHEET BRAIN..      env ARMS"""
import os, sys, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', '../na_check']; sys.argv = ['x', '-']; import gift, torch, plain_5 as J, anyroom as Y, infant2 as I
[__import__(x) for x in os.environ.get('ROOMFILES', 'roomLot,three_clues').split(',') if x]; torch.set_num_threads(int(os.environ.get('TH', 6))); torch.set_grad_enabled(False); OP, DEV, A, D, K = gift.OP, I.DEV, I.A, I.D, I.K; KINDS, N, V, SHEET, FILES = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]), ARG[4:]; assert not set(KINDS) & set('CESl7cjnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒')
ARMS = os.environ.get('ARMS', 'life,new,hand,-hand,go,core,sheets,board,reck').split(','); B = len(FILES); al = [(a, b) for b in range(B) for a in ARMS]; M = len(al); NN = M * N; f_ = J.load(FILES); f_['bank.trust'][:, 0] = math.log(.3); p = {k: torch.cat([v[b:b + 1] for _, b in al]) for k, v in f_.items()}; q = lambda x: x.view(M, N, *x.shape[1:]); f = lambda x: '%.2f' % float(x); t0 = time.time()
F0 = J.fresh(1, 1, opts=OP); n_ = len(F0); PART = dict(core=[(0, None), (2, None)], sheets=[(1, None), (4, None)], board=[(5, 'patches')], reck=[(5, 'rest')], hand=[(n_ - 1, None)]); lo, hi = J.O1 + J.GV + I.W, J.O1 + J.GV + I.W + J.Q * J.CUT[-1]
def parts(a):
    every = list(PART); out = []
    for a in a.split('+'): out += every if a in ('new', 'all') else [x for x in every if x not in a[1:].split('.')] if a.startswith('-') else [x for x in a.split('.') if x in PART]
    return out
def door(st):
    F = J.fresh(M, N, opts=OP); st = [x.clone() for x in st]
    for m, (a, _) in enumerate(al):
        for x in parts(a):
            for j, w in PART[x]:
                if w is None: st[j][m] = F[j][m]
                elif w == 'patches': st[j][m, :, lo:hi] = 0.
                else: st[j][m, :, :lo] = 0.; st[j][m, :, hi:] = 0.
        if a == 'new':
            for j in range(n_): st[j][m] = F[j][m]
    return tuple(st)
goes, twice = (torch.tensor([bool(set(a.split('+')) & set(x)) for a, _ in al], device=DEV) for x in (('go', 'go2'), ('once', 'go2'))); own = torch.tensor([[1. if 'door' in a.split('+') else 0.] for a, _ in al], device=DEV); PC0, PC1 = (p['hand.pace'][:, j].sigmoid().view(M, 1, 1, 1) for j in (0, 1)); L0 = p['hand.prior'].view(M, 1, A, A); L0 = L0.softmax(3) if OP & 8 else L0; print(time.strftime('%X'), f'{N} lives, {V} visits, sheet {SHEET}', 'arms', ARMS, 'brains', [x.split('_')[-2] for x in FILES], '| her hands: learnt at one touch', ' '.join(f(x) for x in p['hand.pace'][::len(ARMS), 0].sigmoid()), 'kept a look', ' '.join('%.3f' % float(x) for x in p['hand.pace'][::len(ARMS), 1].sigmoid()), flush=True)
def doubt(st, felt):      # how sure she was that this act ends elsewhere than it did: so much of all she has learnt of her hands is put down
    a_, e_ = felt[..., D + A:D + 2 * A], felt[..., D:D + A]; did = a_.sum(-1); learnt = (st[-1] * a_[..., None]).sum(2); s = (learnt.amax(-1) - (learnt * e_).sum(-1).clamp(min=0)).clamp(0, 1) * did * goes[:, None]; row = ((L0 + st[-1]) * a_[..., None]).sum(2); off = (row.amax(-1) - (row * e_).sum(-1)).clamp(0, 1) * did      # s: how sure she had learnt to be of another end ; off: how wrong she was altogether
    dv = st[-1] * (1 - s)[..., None, None]; r = PC0 + (1 - PC0) * off[..., None, None]; row_ = a_[..., None]; want = r * (e_[..., None, :] - L0) + (1 - r) * PC1 * dv; pre = (want - PC0 * (e_[..., None, :] - L0)) / ((1 - PC0) * PC1); return (*st[:-1], torch.where(twice.view(M, 1, 1, 1) & (row_ > 0), pre, dv))      # 'pre': so that the brain's own step then ends at 'want'
import own_door as DO; DOWN = [(0, None, None), (2, None, None), (1, None, None), (4, None, None), (n_ - 1, None, None), (5, lo, hi)]; NEWB = J.fresh(M, N, opts=OP)
for k in KINDS:
    Dr = DO.Door(M, N, DEV, busy=float(os.environ.get('BUSY', 32))); SAW = torch.zeros(3, M)
    st, felt, belly = J.fresh(M, N, opts=OP), torch.zeros(NN, 17, device=DEV), torch.full((NN,), .5, device=DEV); HIT, ASK = torch.zeros(V, 3, M), torch.zeros(V, 3, M)
    for v in range(V):
        W_ = []
        for m in range(M): x = I.WORLDS[k](N, torch.Generator(device=DEV).manual_seed(SHEET + 1000 * ord(k) + v), True); x.floor, x.harm, x.room, x.wide, x.store = .2, 1., k, N, belly[m * N:m * N + N].clone(); W_.append(x)
        st = door(st) if v else st; new_ = torch.tensor([a == 'new' for a, _ in al], device=DEV).repeat_interleave(N)[:, None]; felt = torch.where(new_, 0., felt) if v else felt
        for t in range(64):
            for x in W_: x.sense()
            look, snd, lamp, store, alive = torch.cat([x.look.float() for x in W_]), torch.cat([x.sound.float() for x in W_]), torch.cat([x.lamp.float() for x in W_]), torch.cat([x.store.float() for x in W_]), torch.cat([x.alive.float() for x in W_]); st = doubt(st, q(felt)) if (goes | twice).any() else st
            if own.any(): am = Dr.notice(q(look)) * own; Dr.amount = am; st, felt = Dr.put_down(st, NEWB, DOWN, q(felt)); felt = felt.reshape(NN, -1); j_ = 0 if t == 0 and v else 1; SAW[j_] += am.mean(1).cpu() if v else 0.; SAW[2] += am.mean(1).cpu() if not v else 0.
            lg, _, _, st = J.beat(p, q(look), q(store), q(lamp), q(snd), q(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); r_, e_ = [], []; z = 0 if t < 8 else 1 if t < 24 else 2
            for m, x in enumerate(W_):
                i = slice(m * N, m * N + N); best = x.best.clone(); wire = x.wire if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); r, e, ok, pr, _ = x.step(a[i]); on = (best < K).float() * (pr.float() if z == 2 else 1.); HIT[v, z, m] += ((wire.gather(1, lg[i].masked_fill(wire == K, -1e9).argmax(1, keepdim=True))[:, 0] == best).float() * on).sum(); ASK[v, z, m] += on.sum(); r_.append(x.savour.float()); e_.append(e)
            felt = J.felt_of(look, torch.cat(e_), a, torch.cat(r_), alive)
        belly = torch.cat([x.store.float() for x in W_])
    print(f'{time.strftime("%X")} room {k}, {time.time() - t0:.0f} s | asked looks: first visit, 2nd-4th, later | later visits: looks 1-8, 9-24, asked', flush=True)
    for m, (a, b) in enumerate(al): g_ = lambda v0, v1, z: f(HIT[v0:v1, z, m].sum() / ASK[v0:v1, z, m].sum().clamp(min=1)); print(f"   {FILES[b].split('_')[-2]} {a:12s} {g_(0, 1, 2)} {g_(1, 4, 2)} {g_(4, V, 2)} | {g_(4, V, 0)} {g_(4, V, 1)} {g_(4, V, 2)}", flush=True)
    if own.any(): print('   she noticed a door, a visit: at the true door %.2f, elsewhere in the visit %.2f ; in the first visit of her life %.2f' % tuple(float((x * own[:, 0].cpu()).sum() / own.sum().cpu()) / d for x, d in zip(SAW, (V - 1, V - 1, 1))), flush=True)
    G = lambda a, z=2, v0=1: torch.stack([HIT[v0:, z, al.index((a, b))].sum() / ASK[v0:, z, al.index((a, b))].sum().clamp(min=1) for b in range(B)]); base_ = G(ARMS[0]); print('   all later visits, asked looks: ' + ' | '.join(f"{a} {float(G(a).mean()):.3f} [" + ' '.join('%+.3f' % float(x) for x in G(a) - base_) + ']' for a in ARMS), flush=True); print('   all later visits, looks 1-8:   ' + ' | '.join(f"{a} {float(G(a, 0).mean()):.3f}" for a in ARMS), flush=True)
print(time.strftime('%X'), 'END', f'{time.time() - t0:.0f} s')
