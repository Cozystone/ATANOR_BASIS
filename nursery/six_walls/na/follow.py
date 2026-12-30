"""Which clues does she go by? (12-30 09:30, seat na ; the ruler for line A of the lead's dose.sh, the third and this time one that exists)
   Two rulers before this one were empty: told the rule, adding up tables of two is right at every look, and there is no look at which all three tables of two fail.  A score cannot tell how many clues were used.  So ONE clue is changed and nothing else, the memory being the same to the last number, and we look whether her choice goes along with what is good now.
   At looks 33-64 of a visit the look is shown in two ways: as it is, and with one clue of the rule dealt anew: the shapes of two things exchanged | the colours of two things | two things change their seats, each with its shape and colour | another sound | the lamp.  Counted are only the looks at which the good thing is another one then.
   followed = how often she takes what is good NOW, less how often she would have taken it had she not noticed (her choice for the look as it was ; for a change of seats: the same thing where it lies now).  Who does not use the clue: 0, exactly.  Who knows the rule: 1.  Who only wavers: about 0.
   'all three' = the smallest of the three.   Had to take one, empty mind.  (the sound BEFORE cannot be changed at this look: rooms with B are left out)
   python ../na_check/follow.py KINDS LIVES SHEET BIRTH[,BIRTH..] FILE[:copies] ..      (from nursery ; WHO=0,0,0,0,1,1,1,1 says from which birth a copy comes)"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 6))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; import roomLot as RL, three_clues as TC; from same_lives import same
I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; KINDS, N, SHEET, BORN, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3].split(','), ARG[4:]; t0 = time.time(); assert not set(KINDS) & (set(TC.SHUT3) | set(TC.CLOSED3) | {'㊅'}), 'a closed room, or one with the sound before'
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
S_, C_, P_, L_, N_ = RL.S, RL.C, RL.P, RL.L_, RL.N_; NAME = {S_: 'shape', C_: 'colour', P_: 'place', L_: 'lamp', N_: 'sound'}; SW = torch.tensor([[1, 0, 2], [2, 1, 0], [0, 2, 1]], device=DEV)
good = lambda w, cue: TC.good(cue, w.three, *(x[:, None] for x in (w.a0, w.b0, w.c0, w.sb, w.sc)))[:, 0].float().argmax(1)
def dealt(w, x, g):      # the same look with clue x dealt anew -> cue, look, lamp, sound, and where every old place's thing lies now
    n, i = w.n, w.i; cue, stay = w.cue.clone(), torch.arange(3, device=DEV).expand(n, 3); q = SW[torch.randint(0, 3, (n,), generator=g, device=DEV)]; lamp, snd = w.lamp, w.sound
    if x in (S_, C_): cue[..., x] = cue[..., x].gather(1, q)
    elif x == P_: cue[..., S_], cue[..., C_] = cue[..., S_].gather(1, q), cue[..., C_].gather(1, q); stay = q      # an exchange is its own way back
    elif x == L_: cue[..., L_] = 1 - cue[..., L_]; lamp = cue[:, 0, L_].float()
    elif x == N_: cue[..., N_] = (cue[..., N_] + 1 + torch.randint(0, 2, (n, 1), generator=g, device=DEV)) % 3; snd = w.codes[i, cue[:, 0, N_]]
    return cue, torch.cat([w.shape[i[:, None], cue[..., S_]], w.colour[i[:, None], cue[..., C_]]], 2), lamp, snd, stay
def brain(x): x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); return z[[int(j) for j in c[0].split(',')]].to(DEV) if c else z.to(DEV)
th = torch.cat([brain(x) for x in BORN + FILES]); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(th); M, b_ = len(th), len(BORN); WHO = [int(x) for x in os.environ['WHO'].split(',')] if 'WHO' in os.environ else [0] * (M - b_); assert len(WHO) == M - b_, (M, b_); f_ = lambda x, s='%+.3f': ' '.join(s % float(v) for v in x); LEAST = {}
print(f'{M} brains ({b_} births first), {N} lives a kind, sheet {SHEET} | followed: 0 does not use the clue, 1 knows the rule', flush=True)
for k in KINDS:
    three = I.WORLDS[k].three; R = torch.zeros(3, 4, M); ALL = torch.zeros(2, M)
    for m0 in range(0, M, 6):
        q = {x: v[m0:m0 + 6] for x, v in p.items()}; m_ = len(q['where']); NN = m_ * N; V = lambda x: x.view(m_, N, *x.shape[1:]).float(); g, g3 = torch.Generator(device=DEV).manual_seed(SHEET + ord(k)), torch.Generator(device=DEV).manual_seed(SHEET + 7 * ord(k)); s_ = lambda x: x.view(m_, N).sum(1).cpu()
        with same(g, m_, N):
            w = I.WORLDS[k](NN, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; st = J.fresh(m_, N, opts=OP); felt = torch.zeros(NN, 17, device=DEV)
            for t in range(64):
                w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); say = lambda lk, lm, sn: J.beat(q, V(lk), V(store), V(lm), V(sn), V(felt), st, OP); lg, _, _, new = say(look, lamp, snd); lg = lg.reshape(NN, A); a = lg.argmax(1); pk = lg[:, :3].argmax(1); best = w.best.clone(); u = (w.probe & w.alive).float()
                if t >= 32:
                    ALL[:, m0:m0 + 6] += torch.stack([s_((pk == best).float() * u), s_(u)]); assert t > 32 or bool((good(w, w.cue) == best).all())
                    for j, x in enumerate(three):
                        cue, lk, lm, sn, now = dealt(w, x, g3); b2 = good(w, cue); mv = (b2 != now.gather(1, best[:, None])[:, 0]).float() * u; l2 = say(lk, lm, sn)[0].reshape(NN, A); p2 = l2[:, :3].argmax(1); idle = now.gather(1, pk[:, None])[:, 0]; R[j][:, m0:m0 + 6] += torch.stack([s_((p2 == b2).float() * mv), s_((idle == b2).float() * mv), s_(mv), s_((p2 != idle).float() * mv)])
                st = new; r, e, _, _, _ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
    F = (R[:, 0] - R[:, 1]) / R[:, 2]; least = F.min(0)[0]; LEAST[k] = least; up = lambda x: torch.stack([x[b_ + j] - x[WHO[j]] for j in range(M - b_)]) if M > b_ else torch.zeros(0); print(f'{k} right at all looks   births {f_((ALL[0] / ALL[1])[:b_], "%.3f")} | copies {f_((ALL[0] / ALL[1])[b_:], "%.3f")}')
    for j, x in enumerate(three): print(f'   follows the {NAME[x]:6s} births {f_(F[j][:b_])} | copies {f_(F[j][b_:])} | gain {f_(up(F[j]))}   ({int(R[j, 2, 0])} looks a brain ; her choice moves at {float((R[j, 3] / R[j, 2])[0]):.2f} of them at birth)')
    print(f'   ALL THREE (least)  births {f_(least[:b_])} | copies {f_(least[b_:])} | gain {f_(up(least))}   ({time.time() - t0:.0f} s)', flush=True)
if M > b_: z = torch.stack([LEAST[k] for k in KINDS]).mean(0); print(f'mean over {KINDS}, ALL THREE: births {f_(z[:b_])} | copies {f_(z[b_:])} | gain {f_(torch.stack([z[b_ + j] - z[WHO[j]] for j in range(M - b_)]))}')
print('END')
