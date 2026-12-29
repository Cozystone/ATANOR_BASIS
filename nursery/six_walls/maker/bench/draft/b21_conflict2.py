# As b20, with the ear's second sheet (ear/sheet.py: 128 numbers, writes as much as it does not know).  Which heed lets her come when called AND lets her not go to what hurt her a moment ago?
import importlib.util as U
src = open('WORK/maker/bench/draft/b20_conflict.py', encoding='utf-8').read(); cut = src.index("for h in (0., 2., 5., 10., 1000.): say("); src = src[:cut]
def put(a, c, k=1):
    global src; assert src.count(a) == k, (src.count(a), a[:120]); src = src.replace(a, c)
put("def go(heeds,", """q_ = U.spec_from_file_location('maker_sheet', S0 + 'maker/ear/sheet.py'); Sh = U.module_from_spec(q_); q_.loader.exec_module(Sh); ln = np.load(S0 + 'maker/ear/one_ear.npz'); X1 = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); X1 = 1.4 * F.normalize(X1, dim=1)
def go(heeds,""")
put("w = s.word[s.i, pick]; k = (s.r(s.n) * m[w]).long(); s.sound = torch.where((now & (s.sound.abs().sum(1) > 0))[:, None], 1.4 * C[w, k], s.sound); s.said = torch.where(now, pick, s.said)", "s.said = torch.where(now, pick, s.said); some = s.sound.abs().sum(1) > 0; w = s.word[s.i, s.said.clamp(min=0)]; k = (s.r(s.n) * m[w]).long(); s.sound = 1.4 * C[w, k] * some[:, None]; s.full = X1[X_[w, k].clamp(min=0)] * some[:, None]")
put("E = Em.Ear(N); E.heeds[:] = heeds;", "E = Sh.Sheet(N);"); put("lg = E.hear(lg, look, felt * float(v * 64 + t > 0), snd, w.lamp.float());", "lg = torch.cat([lg[:, :3] + heeds * E.hear(look, felt[:, :8] * float(v * 64 + t > 0), w.full, w.lamp.float()), lg[:, 3:]], 1);")
exec(compile(src, 'b20 with the second sheet', 'exec'), globals())
for h in (0., 5., 10., 20., 40., 1000.): say(f'second sheet, heeds {h:g}', go(h))
for h in (0., 5., 10., 20., 40., 1000.): say(f'second sheet, heeds {h:g}, the caller always names what feeds', go(h, true_=1.))
