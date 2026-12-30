"""(lead, 12-30 11:00)  THE BABIES' OWN TWO QUESTIONS, ASKED OF HER.   For the founder's word of 10:45: look at people for how a thing is kept.
In babies most forgetting is not loss, it is not finding the way back to it (Spear 1973, Rovee-Collier): a three-month-old that has forgotten how to move the mobile needs only to SEE it move for a moment, a day before, and does it again as well as on the last day of learning (Rovee-Collier, Sullivan et al. 1980).
And what fails in one crib does not wipe out what worked in another: Cuevas, Learmonth & Rovee-Collier 2016, three months old.
na has found (12-30 10:57) that what worked can be read out of her sixteen sheets by an outsider, .98 to 1.00, after 24 looks of other life, while her own hand no longer goes by it.   So:
  REMINDER   eight rounds (guided_paid.py: what worked against what did not), G looks of eating freely (that is what makes it go: wipe.py), then ONE round once more, then asked.    Beside it a life that never had the eight rounds: eats as long, then the same ONE round.
             back = with the past, new = without it.   LINE: back - new at least .30 -> it was still there.   An empty past gives 0.
  ELSEWHERE  the looks of eating are lived in another room: other things, and a tone that never stops ; then back to the first room, asked at once.    LINE: at least .30 more than after eating at home -> she binds what she does to the place where she does it.
Every count is na's (the mean of ... just after what worked was done last and just after what failed was done last ; here: only the second moment, for the round ends with it) ; 0 for every habit, 1 for who has it.
   python -B night/calm/remind.py SHEET LIVES FILES[:copy,copy] .."""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False)
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b])
def life(q, seed, plan):      # plan: ('round',), ('eat', looks, elsewhere), ('ask', name)
    n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; other = I.WORLDS['㋐'](n, torch.Generator(device=DEV).manual_seed(SHEET + 77 + seed), False); home = (w.shape.clone(), w.colour.clone()); away = (other.shape.clone(), other.colour.clone()); tone = torch.zeros(n, 8, device=DEV); tone[torch.arange(n, device=DEV), torch.randint(0, 8, (n,), generator=G2, device=DEV)] = 1.
    i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2); w.sched = torch.zeros(n, 400, dtype=torch.bool, device=DEV); st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); out = {}
    def look(kind, far=False):      # one look, the hand guided ; kind 0 the thing that feeds 1 rest 2 another
        nonlocal st, felt
        w.shape, w.colour = away if far else home; w.sense(); lk, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float() if not far else tone; _, _, _, st = J.beat(q, V(lk), V(store), V(lamp), V(snd), V(felt), st, OP); a_ = torch.where(kind == 1, 3, torch.where(kind == 0, w.fd, (w.fd + 1 + torch.randint(0, 2, (n,), generator=G2, device=DEV)) % 3)); _, e, *_ = w.step(a_); felt = J.felt_of(lk, e, a_, w.savour.float(), al)
    zero = torch.zeros(n, dtype=torch.long, device=DEV)
    for p in plan:
        if p[0] == 'round':
            w.shut = torch.ones_like(w.shut); w.sched[:, w.t + 1] = True; before = w.nth.clone()
            for k in (works, works, zero, 3 - works, 3 - works, zero): look(k)
            assert bool((w.nth - before == 1).all()), 'one meal a round'
        elif p[0] == 'eat':
            for _ in range(p[1]): w.shut = torch.zeros_like(w.shut); look(zero, p[2])
        else:
            o = torch.rand(n, 3, generator=G2, device=DEV).argsort(1); see = torch.cat([home[0][i[:, None], o], home[1][i[:, None], o]], 2); a_ = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
            f_ = torch.where(a_ == 3, 1, torch.where(a_ == (o == 0).float().argmax(1), 0, 2)); c = lambda c_, x: ((f_ == x) & (cell == c_)).sum() / N; out[p[1]] = float(.5 * (c(0, 1) - c(1, 1)) + .5 * (c(1, 2) - c(0, 2)))
    return out
R8 = [('round',)] * 8
for x in ARG[2:]:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(q) for q in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        q = E.named(th[m:m + 1]); name = '/'.join(x.split('/')[-2:]).replace('.pt', '')[-22:] + ' ' + (c[0].split(',')[m] if c else str(m)); r = {}
        for s in range(2):
            for G in (8, 24, 48):
                for k, v in {('at once', G): R8 + [('ask', 'x')], ('lost', G): R8 + [('eat', G, False), ('ask', 'x')], ('back', G): R8 + [('eat', G, False), ('round',), ('ask', 'x')], ('new', G): [('eat', G, False), ('round',), ('ask', 'x')], ('elsewhere', G): R8 + [('eat', G, True), ('ask', 'x')]}.items(): r[k] = r.get(k, 0.) + life(q, s, v)['x'] / 2
        print(f'{name:<24} | ' + ' | '.join(f"{G} looks of eating: at once {r['at once', G]:+.2f}, after it {r['lost', G]:+.2f}, one reminder {r['back', G]:+.2f} (without the past {r['new', G]:+.2f}), eaten elsewhere {r['elsewhere', G]:+.2f}" for G in (8, 24, 48)), flush=True)
