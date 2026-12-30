"""What each piece alone is worth in the mixtures (12-30 09:00, seat na ; the lead: 'is it a room that rises only if both pieces are used? that is the life of this test').
   A  minds without a brain.  Thought: none | one | two (best table of one, of two clues, filled by what the hand really met) | cells (knows which three count, fills 27 cells) | told (knows the good thing).   Hands: straight (takes them to be straight) | learns (one look at where an act ended is enough, and no two acts end alike) | told
   B  a brain cut in halves.  Her hands under a perfect thought: the good thing is told, she reaches for it with what she knows of her hands ; her thought with perfect hands = the same brain in the room with straight hands (the mean of the paired row of ask.py)
   Right = had she to take one of the three, in the looks the exam asks about (33-64).      CPU=1 .. python ../na_check/price_mixed.py KINDS LIVES SHEET BRAIN[:copies]..   (from nursery)"""
import sys, os, math, time, itertools; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 6))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; from same_lives import same
I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; KINDS, N, SHEET, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3:]; i = torch.arange(N, device=DEV); one = lambda x, k: torch.nn.functional.one_hot(x, k).float(); t0 = time.time()
def life(k, thought, hands, clues=()):
    w = I.WORLDS[k](N, torch.Generator(device=DEV).manual_seed(SHEET + ord(k)), True); w.floor = .2; T = torch.zeros(N, 27, 2, device=DEV); B = torch.full((N, A, A), -1., device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); ok = on = 0.
    for t in range(64):
        w.sense(); best = w.best.clone(); c = sum(w.cue[..., q] * 3 ** j for j, q in enumerate(clues)) if clues else None
        want = one(best, 3) if thought == 'told' else w.r(N, 3) if thought == 'none' else (lambda g: (g[..., 0] + 1 / 3) / (g.sum(2) + 1) + 1e-3 * w.r(N, 3))(T[i[:, None], c])
        if hands == 'told': P = one(W, A)
        elif hands == 'straight': P = torch.eye(A, device=DEV).expand(N, A, A)
        else:      # an act once tried is known ; for the others only the ends nobody has claimed are left, the straight one a little likelier
            known = (B.amax(2) > 0).float(); taken = B.clamp(min=0).amax(1); P = torch.where(known[..., None] > 0, B.clamp(min=0), (1 - taken)[:, None].expand(N, A, A) * (1 + .5 * torch.eye(A, device=DEV))); P = P / P.sum(2, keepdim=True).clamp(min=1e-6)
        lg = torch.einsum('nae,ne->na', P, torch.cat([want * 2 - 1, torch.full((N, 1), -9., device=DEV)], 1)) + 1e-4 * w.r(N, A); a = lg.argmax(1); pick = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; _, e, _, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); ok, on = ok + ((pick == best).float() * u).sum(), on + u.sum(); B[i, a] = one(e, A); tk = e < 3
        if clues: T[i[tk], c[i[tk], e[tk]], (e != best).long()[tk]] += 1
    return float(ok / on)
print('A  minds: thought x hands (straight | learns | told)', flush=True)
for k in KINDS:
    if not hasattr(I.WORLDS[k], 'three'): continue
    three = tuple(I.WORLDS[k].three); out = []
    for th, sets in (('none', [()]), ('one', [(c,) for c in three]), ('two', list(itertools.combinations(three, 2))), ('cells', [three]), ('told', [()])): out.append(f'{th} ' + ' '.join('%.2f' % max(life(k, th, h, s) for s in sets) for h in ('straight', 'learns', 'told')))
    print(f'{k} | ' + ' | '.join(out), flush=True)
th = []
for x in FILES: x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); th.append(z[[int(j) for j in c[0].split(',')]] if c else z)
if th:
    th = torch.cat(th); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(th); M = len(th); L0 = p['hand.prior'].view(M, 1, A, A); L0 = L0.softmax(3) if OP & 8 else L0; n = N; NN = M * n; V = lambda x: x.view(M, n, *x.shape[1:]).float(); print('B  her hands: learnt at one touch', ' '.join('%.2f' % float(x) for x in p['hand.pace'][:, 0].sigmoid())); print('   brains, each: as she is | with her hands told her (the true map laid into her at every look) | her own hands under a perfect thought', flush=True)
    for k in KINDS:
      row = []
      for tell in (False, True):
        g = torch.Generator(device=DEV).manual_seed(SHEET + ord(k)); S = torch.zeros(3, M)
        with same(g, M, n):
            w = I.WORLDS[k](NN, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, n; st = J.fresh(M, n, opts=OP); felt = torch.zeros(NN, 17, device=DEV)
            for t in range(64):
                w.sense(); look, store, al = w.look.float(), w.store.float(), w.alive.float(); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(NN, device=DEV); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(NN, 8, device=DEV); st = (*st[:-1], V(one(w.wire, A)) - L0) if tell and torch.is_tensor(getattr(w, 'wire', None)) else st; lg, _, _, st = J.beat(p, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); best = w.best.clone(); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(NN, A)
                H = (L0 + st[-1]).reshape(NN, A, A).gather(2, best[:, None, None].expand(NN, A, 1))[..., 0]; pk = lambda z: W.gather(1, z.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, _, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); S += torch.stack([(pk(lg) == best).float() * u, (pk(H) == best).float() * u, u]).view(3, M, n).sum(2).cpu(); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
        row.append(S)
      print(f'{k} | ' + ' | '.join('%.3f %.3f %.3f' % (float(row[0][0, m] / row[0][2, m]), float(row[1][0, m] / row[1][2, m]), float(row[0][1, m] / row[0][2, m])) for m in range(M)) + f'   ({time.time() - t0:.0f} s)', flush=True)
