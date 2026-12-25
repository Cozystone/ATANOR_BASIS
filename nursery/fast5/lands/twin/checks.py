"""checks.py: does lands.WV do what fast5/LANDS.md says?      python checks.py [LIVES]
What can be seen from outside (looks, lamp, sound, belly) is used wherever it is enough; the good place and the belly are worked out again in plain Python numbers, not in torch.
z: distance from the expected share in chance errors. A share that is off by more than 4 chance errors, or any exact rule broken once, is counted as a failure."""
import os, sys, time, math, itertools
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '6'); sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
torch.set_num_threads(6)
import lands as Ld
from lands import WV, NEVER, LIVED, ENDS, STAND, name, pieces, kind, DEV, K, A
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20000; fails, zs = [], []; t0 = time.time()
gen = lambda s: torch.Generator(device=DEV).manual_seed(s)


def share(what, hit, of, want):
    hit, of = float(hit), float(of); p = hit / of; se = math.sqrt(want * (1 - want) / of); z = (p - want) / se if se else 0.; zs.append(z)
    if abs(z) > 4: fails.append(what)
    return f'{p:.4f} (want {want:.4f}, z {z:+.1f})'
def shares(what, x, m, want=None):      # x: numbers 0..m-1; every one equally often
    x = x.flatten(); c = torch.bincount(x, minlength=m).double(); want = want or 1 / m; z = (c / len(x) - want) / math.sqrt(want * (1 - want) / len(x)); chi = float(((c - len(x) * want) ** 2 / (len(x) * want)).sum()); zs.extend(z.tolist())
    if float(z.abs().max()) > 4 or len(c) > m: fails.append(what)
    return f'{len(x)} draws, {float(c.min()) / len(x):.4f} .. {float(c.max()) / len(x):.4f} (want {want:.4f}), largest |z| {float(z.abs().max()):.1f}, chi2 {chi:.1f} on {m - 1}'
def exact(what, ok):
    if not ok: fails.append(what)
    return 'yes' if ok else 'NO !!!!'


# ------------------------------------------------------------------ by hand
def place_by_hand(q, taste, tones, g, s, base, lamp, sound, look):
    """the good place from the sheet's own words, from what is seen and heard, in plain numbers"""
    sign, worth = (q // 2) % 3, q // 6
    if sign == 0: c = 0
    elif sign == 1: c = 1 if lamp > .5 else 0
    else: far = [sum((u - v) ** 2 for u, v in zip(tones[b], sound)) for b in (0, 1)]; c = 0 if far[0] < far[1] else 1      # which of the two tones is heard
    if worth == 2:
        dot = [sum(u * v for u, v in zip(taste, look[j])) for j in range(3)]; best = 0
        for j in (1, 2):
            if (dot[j] > dot[best]) if c == 0 else (dot[j] < dot[best]): best = j
        return best
    k = (g + c * s) % 3
    if worth == 1: return k
    return [j for j in range(3) if look[j] == base[k]][0]      # where the good thing stands, known by its look


def life_by_hand(n, seed, hid, player, secs=128, **choices):
    """the same lives lived by WV and by hand, act for act"""
    w = WV(n, gen(seed), hid, **choices); dice = gen(seed + 1); belly = [.5] * n; dead = [False] * n; bad = dict(place=0, belly=0., death=0, right=0, asked=0, ended=0); right = of = 0; low = [1.] * n; near = 0
    for t in range(secs):
        w.sense(); q, taste, tones, g, s, base, lamp, sound, look, wire, best, fl = (getattr(w, k).tolist() for k in ('q', 'taste', 'tones', 'g_', 's_', 'base', 'lamp', 'sound', 'look', 'wire', 'best', 'floor')); al = w.alive.tolist()
        mine = [place_by_hand(q[i], taste[i], tones[i], g[i], s[i], base[i], lamp[i], sound[i], look[i]) for i in range(n)]; bad['place'] += sum(m != b for m, b in zip(mine, best))
        if player == 'knows': a = [wire[i].index(mine[i]) for i in range(n)]
        elif player == 'random': a = torch.randint(0, 4, (n,), generator=dice, device=DEV).tolist()
        else: a = [player] * n
        r, e, ok, pr, died = w.step(torch.tensor(a, device=DEV)); st = w.store.tolist(); e, ok, pr, died = e.tolist(), ok.tolist(), pr.tolist(), died.tolist(); hm, hu = (torch.as_tensor(x, dtype=torch.float64).expand(n).tolist() for x in (w.harm, w.hunger))
        for i in range(n):
            end = wire[i][a[i]]; bad['ended'] += end != e[i]; good = end == mine[i]; bad['right'] += good != ok[i]; bad['asked'] += pr[i] != (not dead[i]); right += good and not dead[i]; of += not dead[i]
            if dead[i]: bad['belly'] = max(bad['belly'], abs(st[i])); bad['death'] += died[i]; continue
            belly[i] += (.15 if good else 0. if end == 3 else -.075 * hm[i]) - .05 * hu[i]; belly[i] = min(1., max(.2 if fl[i] > .1 else 0., belly[i]))
            now = belly[i] <= 1e-9; near += now; bad['death'] += now != died[i]; dead[i] = now; bad['belly'] = max(bad['belly'], abs(st[i] - belly[i]) if not now else abs(st[i])); low[i] = min(low[i], belly[i])
    return right / max(of, 1), of, bad, low, sum(dead) / n, w


# ------------------------------------------------------------------
print(f'lives for the counts: {N}; processor only: {not torch.cuda.is_available()}')
print('\n1. THE KINDS'); print('  the kinds never lived and the twelve lived are those of the sheet:', exact('lists of kinds', tuple(NEVER) == (3, 4, 7, 8, 12, 17) and tuple(LIVED) == (0, 1, 2, 5, 6, 9, 10, 11, 13, 14, 15, 16))); have = [pieces(q) for q in LIVED]
print('  numbers and pieces agree:', exact('kind numbers', all(kind(*pieces(q)) == q for q in range(18)) and len({pieces(q) for q in range(18)}) == 18), '| never lived:', ', '.join(f'{q} {name(q)}' for q in NEVER))
print('  every pair of pieces of the 18 kinds is lived somewhere:', exact('pairs lived', all(any(h[i] == p[i] and h[j] == p[j] for h in have) for p in map(pieces, range(18)) for i, j in ((0, 1), (0, 2), (1, 2)))))
for hid, pool in ((True, NEVER), (False, LIVED)):
    w = WV(N * 3, gen(11 + hid), hid); at = torch.full((18,), -1, dtype=torch.long); at[list(pool)] = torch.arange(len(pool)); print(f'  {"exam" if hid else "childhood"}: only its own {len(pool)} kinds {exact("pool", bool((at[w.q] >= 0).all()))}; {shares("kinds", at[w.q], len(pool))}')
    cr = w.q % 2 == 1; no = (w.wire[:, None] == ENDS[None]).all(2).long().argmax(1); print(f'    straight hands are straight {exact("straight", bool((w.wire[~cr] == torch.arange(4)).all()))}; crossed: 24 orders, {shares("orders of the ends", no[cr], 24)}; straight among the crossed {share("straight among crossed", (no[cr] == 0).sum(), cr.sum(), 1 / 24)}')
for hid, inside, outside in ((False, 'lived', NEVER), (True, 'never lived', LIVED)):      # what a life IS, whatever its number says: crossed hands that come out straight are straight hands
    w = WV(N * 10, gen(61 + hid), hid); straight = (w.wire == torch.arange(4)).all(1); true = torch.where(straight, w.q - w.q % 2, w.q); out = torch.isin(true, torch.tensor(outside)); by = {int(k): int((true == k).sum()) for k in true[out].unique()}
    print(f'  {"exam" if hid else "childhood"}: {N * 10} lives whose number is a {inside} kind; in {int(out.sum())} of them ({float(out.float().mean()):.4f}; expected {3 / len(w.pool) / 24:.4f}) the crossed hands came out straight and the life is in truth one of the other set: {by}')
w = WV(N, gen(7), False); print('  childhood: belly held in', share('held half', w.fed.sum(), N, .5), 'of the lives; exam: held at .2 in all', exact('exam held', bool((WV(N, gen(7), True).floor == .2).all())), '; childhood floors are .2 or 0', exact('floors', bool((w.floor == torch.where(w.fed, .2, 0.)).all())))
w = WV(N, gen(2), True, only=[5, 14]); print('  a list of kinds asked for is kept:', exact('only', set(w.q.unique().tolist()) == {5, 14}), share('two kinds asked', (w.q == 5).sum(), N, .5))

print('\n2. A WHOLE LIFE SEEN FROM OUTSIDE (128 seconds)')
for form, hid, law in (('exam', True, False), ('childhood', False, False), ('exam, lawless', True, True), ('childhood, lawless', False, True)):
    n = N; w = WV(n, gen(21 + 2 * hid + law), hid, lawless=law); Lk, La, So, O, G_, S_, B, Q_, Wi, Ta, Do, Al = ([] for _ in range(12)); tones0 = w.tones.clone(); die = gen(5)
    for t in range(128):
        w.sense(); lk = w.look; key = (lk * torch.tensor([3.1, -1.7, .9, 2.3, -.4, 1.1, 5.3, -2.9])).sum(2).sort(1).values      # the three looks whatever their order, as three numbers
        for z, x in zip((Lk, La, So, O, G_, S_, B, Q_, Wi, Ta, Do, Al), (key, w.lampnow, w.sound, w.o, w.g_, w.s_, w.best, w.q, w.wire, w.taste, w.door, w.alive)): z.append(x.clone())
        if t == 0: x = lk.double(); print(f'  {form}: looks have length 1 {exact("look length", bool(((x * x).sum(2) - 1).abs().max() < 1e-6))}, mean of a number {float(x.mean()):+.4f}, spread {float(x.std()):.4f} (want {8 ** -.5:.4f}), two looks of a room: mean product {float((x[:, 0] * x[:, 1]).sum(1).mean()):+.4f}, spread {float((x[:, 0] * x[:, 1]).sum(1).std()):.4f} (want .3536)'); y = w.tones.double(); print(f'    tones have length 1 {exact("tone length", bool(((y * y).sum(2) - 1).abs().max() < 1e-6))}, product of the two of a life: mean {float((y[:, 0] * y[:, 1]).sum(1).mean()):+.4f}, spread {float((y[:, 0] * y[:, 1]).sum(1).std()):.4f} (want .3536)')
        w.step(torch.randint(0, 4, (n,), generator=die))
    Lk, La, So, O, G_, S_, B, Q_, Wi, Ta, Do, Al = (torch.stack(z, 1) for z in (Lk, La, So, O, G_, S_, B, Q_, Wi, Ta, Do, Al))
    new = torch.cat([torch.ones(n, 1, dtype=torch.bool), (Lk[:, 1:] - Lk[:, :-1]).abs().amax(2) > 1e-6], 1); print(f'    doors: new looks exactly where the room says there is a door {exact("doors", bool((new == Do).all()))}', end='; ')
    old = (Lk[:, 1:, :, None] == Lk[:, :-1, None, :]).flatten(2).any(2)[new[:, 1:]].float().mean(); print(f'a look of the old room met again in the new one at {float(old):.6f} of doors: none {exact("three new looks", float(old) < 1e-4)}', end='; ')      # each of the three against each of the three (as single numbers: two different looks give the same number about once in ten million)
    if hid: print('doors at 0, 8, .. 120 and nowhere else', exact('exam doors', bool((new == (torch.arange(128) % 8 == 0)[None]).all())))
    else:
        where = [torch.where(new[i])[0] for i in range(min(n, 20000))]; Ln = torch.stack([(x[1:10] - x[:9]) for x in where]); print(f'first nine rooms (always whole): {int(Ln.min())} to {int(Ln.max())} s; lengths {shares("room lengths", Ln - 5, 7)}; rooms in 128 s: {float(new.sum(1).float().mean()):.2f}; neighbouring lengths go together: r = {float(torch.corrcoef(torch.stack([Ln[:, :-1].flatten().double(), Ln[:, 1:].flatten().double()]))[0, 1]):+.4f}')
    bell = ((So - tones0[:, None, 1]).abs().amax(2) < 1e-6); off = ((So - tones0[:, None, 0]).abs().amax(2) < 1e-6); print(f'    the sound is one of the two tones of the life, always {exact("tones", bool((bell ^ off).all()))}; at second 0: lamp on {share("lamp at 0", La[:, 0].sum(), n, .5)}, bell on {share("bell at 0", bell[:, 0].sum(), n, .5)}, both {share("both at 0", (La[:, 0] & bell[:, 0]).sum(), n, .25)}')
    fl, fb = La[:, 1:] ^ La[:, :-1], bell[:, 1:] ^ bell[:, :-1]; dr = new[:, 1:]; print(f'    flicker a second: lamp {share("lamp flicker", fl.sum(), fl.numel(), .15)}, bell {share("bell flicker", fb.sum(), fb.numel(), .15)}, both at once {share("both flicker", (fl & fb).sum(), fl.numel(), .0225)}; at a door: lamp {share("lamp at doors", fl[dr].sum(), dr.sum(), .15)}, bell {share("bell at doors", fb[dr].sum(), dr.sum(), .15)}')
    num = O[:, :, 0] * 9 + O[:, :, 1] * 3 + O[:, :, 2]; code = {int(a * 9 + b * 3 + c): k for k, (a, b, c) in enumerate(STAND.tolist())}; ix = torch.full((27,), -1, dtype=torch.long); ix[list(code)] = torch.tensor(list(code.values())); on = ix[num]; print(f'    order of the things: {shares("orders", on, 6)}; same as the second before {share("order again", (on[:, 1:] == on[:, :-1]).sum(), on[:, 1:].numel(), 1 / 6)}')
    print(f'    at doors: g {shares("g", G_[Do], 3)}; s {shares("s", S_[Do] - 1, 2)}; the good place is each of the three equally often: {shares("good place", B[:, ::7], 3)}')
    be = torch.arange(128)[None].expand(n, -1); prev = torch.where(new, be, -1).cummax(1).values; prev = torch.cat([prev[:, :1], prev[:, :-1]], 1); later = new.clone(); later[:, 0] = False; back = lambda Z: Z.gather(1, prev.clamp(min=0))[later]      # the second of the door before this one
    print(f'    from room to room: g the same again {share("g again", (G_[later] == back(G_)).sum(), later.sum(), 1 / 3)}, s the same again {share("s again", (S_[later] == back(S_)).sum(), later.sum(), .5)}')
    no = (Wi[:, :, 0] * 64 + Wi[:, :, 1] * 16 + Wi[:, :, 2] * 4 + Wi[:, :, 3]); xx = (Q_[later] % 2 == 1) & (back(Q_) % 2 == 1)
    if law: print(f'    from a room of crossed hands to the next with crossed hands: the same order again {share("order of ends again", (no[later] == back(no))[xx].sum(), xx.sum(), 1 / 24)}')
    same = (Q_[:, 1:] == Q_[:, :-1]), (Wi[:, 1:] == Wi[:, :-1]).all(2), (Ta[:, 1:] == Ta[:, :-1]).all(2); pool = NEVER if hid else LIVED
    if not law: print('    kind, hands and taste never change:', exact('land stays', all(bool(x.all()) for x in same)))
    else: at = torch.full((18,), -1, dtype=torch.long); at[list(pool)] = torch.arange(len(pool)); print(f'    between doors kind, hands and taste stay {exact("lawless between doors", all(bool(x[~dr].all()) for x in same))}; at a door the taste is always new {exact("taste new", not bool(same[2][dr].any()))}, the kind is the same again {share("kind again", same[0][dr].sum(), dr.sum(), 1 / len(pool))}; kinds of all rooms {shares("lawless kinds", at[Q_[Do]], len(pool))}')

print('\n3. THE GOOD PLACE AND THE BELLY WORKED OUT AGAIN BY HAND (plain Python numbers), all 18 kinds')
for form, hid, kw in (('exam', True, {}), ('childhood', False, {}), ('childhood, nobody held, hunger 1.3, harm .5', False, dict(held=False, hunger=1.3, harm=.5)), ('exam, lawless', True, dict(lawless=True))):
    for player in ('knows', 'random'):
        p, of, bad, low, dead, w = life_by_hand(540, 31, hid, player, only=range(18), **kw); held = float(w.fed.float().mean())
        print(f'  {form:43s} {player:6s}: {of} asked; good place differs {bad["place"]}, end {bad["ended"]}, right {bad["right"]}, asked {bad["asked"]}, death {bad["death"]} times; belly differs by at most {bad["belly"]:.1e}; right {p:.4f}; held lives {held:.2f}, died {dead:.3f}, lowest belly of held lives {min([x for x, f in zip(low, w.fed.tolist()) if f] or [9]):.3f}, of the others {min([x for x, f in zip(low, w.fed.tolist()) if not f] or [9]):.3f}', flush=True)
        for k in ('place', 'ended', 'right', 'asked', 'death'):
            if bad[k]: fails.append(f'{form} {player} {k}')
        if bad['belly'] > 1e-5: fails.append(f'{form} {player} belly')
        if player == 'knows' and p != 1.: fails.append(f'{form} knows')
p, of, bad, low, dead, w = life_by_hand(200, 32, False, 3, secs=12, only=[0], held=False); print(f'  one who only rests from birth (straight hands, act 3): .5 - 10 x .05 = 0, dead after second 10; by hand dead {dead:.2f}, WV dies at another second in {bad["death"]} cases')
if bad['death']: fails.append('death of the resting')

def whole_numbers(hair, hid=False, n=N, seed=51):      # the belly counted in steps of .025 = 1/40: start 20, top 40, held 8; good +6-2, bad -3-2, no place -2
    old, Ld.HAIR = Ld.HAIR, hair; w = WV(n, gen(seed), hid); die = gen(seed + 1); b = torch.full((n,), 20); on = torch.ones(n, dtype=torch.bool); low = torch.where(w.fed, 8, 0); mine, its = torch.full((n,), 999), torch.full((n,), 999); worst = 0.
    for t in range(128):
        w.sense(); a = torch.randint(0, 4, (n,), generator=die); e = w.wire[torch.arange(n), a]; b = torch.where(on, torch.minimum(torch.maximum(b + torch.where(e == w.best, 6, torch.where(e < 3, -3, 0)) - 2, low), torch.tensor(40)), 0); w.step(a)
        both = on & w.alive; worst = max(worst, float((w.store.double() * 40 - b).abs()[both].max()) / 40 if bool(both.any()) else 0.); mine = torch.where(on & (b <= 0), t, mine); on = on & (b > 0); its = torch.where(~w.alive & (its == 999), t, its)
    Ld.HAIR = old; d = its != mine; dead = mine < 999; return int(d.sum()), int(dead.sum()), float((its - mine)[d].double().mean()) if bool(d.any()) else 0., worst
for form, hid in (('childhood', False), ('exam', True)):
    d, dead, late, worst = whole_numbers(Ld.HAIR, hid); print(f'  {form}, the belly counted in whole steps of .025, {N} random lives: {dead} deaths, {d} at another second; belly differs by at most {worst:.1e}')
    if d or worst > 1e-5: fails.append(f'{form} whole numbers')
d, dead, late, worst = whole_numbers(0.); print(f'  the same childhood lives if rounding decides (store <= 0 in single precision): {d} of {dead} deaths ({d / max(dead, 1):.3f}) fall at another second, on average {late:+.2f} s')

print('\n4. PLAYERS, many lives')
for form, hid, kw in (('exam', True, {}), ('childhood', False, {}), ('exam, lawless', True, dict(lawless=True))):
    for player in ('knows', 'random', 'always act 0', 'always act 3'):
        w = WV(N, gen(41), hid, **kw); die = gen(42); hit = ask = 0; bel = []; Wr = []
        for t in range(128): w.sense(); a = w.knower() if player == 'knows' else torch.randint(0, 4, (N,), generator=die) if player == 'random' else torch.full((N,), int(player[-1])); bel.append((w.store * w.alive).mean().item()); _, _, ok, pr, _ = w.step(a); hit += int((ok & pr).sum()); ask += int(pr.sum()); Wr.append((~ok).float())
        W_ = torch.stack(Wr, 1).view(N, 16, 8).sum(2) if hid else None; fed, un = w.fed, ~w.fed
        print(f'  {form:14s} {player:13s} right {hit / ask:.4f}' + (f' (z {(hit / ask - .25) / math.sqrt(.25 * .75 / ask):+.1f} from .25)' if player == 'random' else '') + (f', W(1) {float(W_[:, 0].mean()):.3f}, W(9..16) {float(W_[:, 8:].mean()):.3f}' if hid else '') + f'; mean belly {sum(bel) / 128:.3f}, alive at the end: held {float(w.alive[fed].float().mean()):.3f}' + (f', not held {float(w.alive[un].float().mean()):.3f}' if bool(un.any()) else ''), flush=True)
        if player == 'knows' and hit != ask: fails.append('knower ' + form)
        if player == 'random': share('random player ' + form, hit, ask, .25)

print(f'\n{len(zs)} shares compared with their expected value: {sum(abs(z) > 2 for z in zs)} beyond 2 chance errors (expected about {.0455 * len(zs):.0f}), {sum(abs(z) > 3 for z in zs)} beyond 3 (expected {.0027 * len(zs):.1f}), largest {max(map(abs, zs)):.1f}')
print('FAILURES:', fails or 'none', f'({time.time() - t0:.0f} s)')
