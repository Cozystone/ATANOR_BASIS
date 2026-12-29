# When ear and brain pull apart (after b20, b21).  The hand is drawn to the named thing by the ear's sheet; the brain's own leaning is bounded (4.3 in all), so a strong word drowns it: at heed 1000 she goes to what hurt her a moment ago as often as to what fed her (.74 / .82).
# But the brain also says, for every act, what it expects to FEEL (the third thing one thought gives; nothing in her life listens to it so far, board 14).  Does it foresee the hurt?  And if the hand listens to that too (one more number, care), does she come when called and yet not go to what she knows hurts?
import importlib.util as U
src = open('WORK/maker/bench/draft/b21_conflict2.py', encoding='utf-8').read(); cut = src.index("exec(compile(src, 'b20 with the second sheet'"); head = src[:cut]; exec(compile(head, 'head', 'exec'), globals())      # -> src: b20 mended for the second sheet
def put2(a, c, k=1):
    global src; assert src.count(a) == k, (src.count(a), a[:120]); src = src.replace(a, c)
put2("def go(heeds,", "FEEL = []\ndef go(heeds, care=0., only=False,"); put2("lg, _, _, st = J.beat(", "lg, _, fo, st = J.beat("); put2("lg = lg.reshape(N, A) if brain", "fo = fo.reshape(N, A); lg = lg.reshape(N, A) if brain")
put2("lg[:, 3:]], 1);", "lg[:, 3:]], 1) + care * fo * ((w.lamp > 0).float()[:, None] if only else 1.);")
put2("r, e, *_ = w.step(a);", "named_at = (o == named[:, None]).float().argmax(1); FEEL.append((fo[ix, named_at][c].clone(), ro[c].clone(), knew[c].clone(), (fo[:, :3].max(1)[0] - fo[ix, named_at])[c].clone())) if v == 0 and heeds == 0 and care == 0 else None; r, e, *_ = w.step(a);")
exec(compile(src, 'b20 with foresight', 'exec'), globals())
say('heeds 0', go(0.)); x, ro, kn, _ = (torch.cat(z_) for z_ in zip(*FEEL)); print('what she expects to feel of the named thing, by what it truly is now (feeds, nothing, hurts): all ' + ' '.join(f'{float(x[ro == r_].mean()):.2f}+-{float(x[ro == r_].std()):.2f}' for r_ in range(3)) + ' | when she had felt that on it last ' + ' '.join(f'{float(x[(ro == r_) & kn].mean()):.2f}+-{float(x[(ro == r_) & kn].std()):.2f}' for r_ in range(3)), flush=True)
a, b = x[(ro == 0) & kn], x[(ro == 2) & kn]; print(f'of two named things, one known to feed, one known to hurt: she expects better of the feeding one in {float((a[:, None] > b[None]).float().mean()):.2f} (known), {float((x[ro == 0][:, None] > x[ro == 2][None]).float().mean()):.2f} (all)', flush=True); sd = float(x.std()); print(f'spread of what she expects {sd:.2f}')
for h in (20., 1000.):
    for c_ in (0., 1., 3., 10., 30.): say(f'heeds {h:g}, care {c_:g} (in spreads)', go(h, care=c_ / sd * (1 if h < 100 else 50)))
for c_ in (0., 3., 10.): say(f'heeds 20, care {c_:g}, only when called', go(20., care=c_ / sd, only=True))
for c_ in (0., 3., 10.): say(f'heeds 20, care {c_:g}, the caller always names what feeds', go(20., care=c_ / sd, true_=1.))
