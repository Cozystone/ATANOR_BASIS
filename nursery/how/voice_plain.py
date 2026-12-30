"""(lead, 12-30 11:48: the same for the home child's own body, nothing given besides)
(lead, 12-30 10:33)  HOW LOUD IS THE LESSON AT THE ONE LOOK THAT MATTERS?   (life's find of 10:29, here for the rooms with covers)
Frozen brains live in a room as in the lesson (acts drawn from their own chances, belly floors 0 and .2).  At the first look under every cover after the first one of the visit: the surprise the lesson would teach with (GAE .95/.95 with the brain's own worth, divided as the lesson divides it),
when the act is the one that works in this house, less when it is another one ; for each of the three ways, with its wobble.   A room whose voice is silent or turned round there cannot teach, however long one lives in it.
   python -B night/calm/voice.py SHEET LIVES KIND "name=value,.." ["name=value,.."]..   FILES=birth,birth.. (out/snap births) or FILE:copy
   last number: squares of (difference over wobble), signed, summed over births and ways ; and how often the needed act is done at all."""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; from pathlib import Path
import torch, anyroom as Y, how_rooms as H, how_gap as GP, how_busy; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = 1901858568; SHEET, N, KIND = int(ARG[0]), int(ARG[1]), ARG[2]; H.How.told = True; torch.set_grad_enabled(False)
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
GP.open_the_door(Y, Path('fast9')); S0 = .54
def flat(z):
    th = torch.zeros(len(z), max(b for a, b, _ in E.OFF.values()), device=DEV)
    for m, d in enumerate(z):
        for k, (a, b, _) in E.OFF.items(): th[m, a:b] = d[k].flatten().to(DEV)
    return th
NAMES, TH = [], []
for x in os.environ.get('FILES', '4286,4283,4284,4285').split(','):
    if ':' in x: p, c = x.rsplit(':', 1); z = torch.load(p, map_location='cpu', weights_only=False); TH.append(flat([z[int(c)]])); NAMES.append(p.split('/')[-2] + '/' + p.split('/')[-1][:-3] + ':' + c)
    else: TH.append(E.load([f'out/snap/one5_yIL892ADGHKNPRJm_{x}_u300.pt'])); NAMES.append(x)
TH = torch.cat(TH); M = len(TH)
def one(setting):
    C = I.WORLDS[KIND]; old = {}
    for kv in [q for q in setting.split(',') if q]: k, v = kv.split('='); old[k] = getattr(C, k); setattr(C, k, tuple(int(x_) for x_ in v.split('/')) if '/' in v else type(getattr(C, k))(float(v)))
    harm, parts = float(os.environ.get('HARM', 1)), []
    for again in range(int(os.environ.get('AGAIN', 2))): parts.append(live(harm, SHEET + 7919 * again))
    A, fresh_later, first, way, eats, sd = [torch.cat([q[j] for q in parts], 2 if j < 5 else 0) for j in range(6)]; tot, out = 0., []
    for m in range(M):
        q = []
        for w in range(3):
            s = fresh_later[m] & (way[m] == w); r, x = A[m][s & (first[m] == w)], A[m][s & (first[m] != w)]
            if len(r) < 3 or len(x) < 3: q.append(f'  -  (done {len(r)} of {len(r) + len(x)})'); continue
            d = float(r.mean() - x.mean()); e = float((r.var() / len(r) + x.var() / len(x)) ** .5); z = d / e; tot += z * abs(z); q.append(f'{d:+.2f}({e:.2f}, done {len(r) / (len(r) + len(x)):.2f})')
        out.append(f"     {NAMES[m]:<14} again {q[0]} | leave {q[1]} | other {q[2]} | spread {float(sd[m::M].mean()):.2f} covers later {int(fresh_later[m].sum())} | food {float(eats[m].float().mean()):.3f}")
    print(f'{KIND} {setting or "as it is"} harm {harm}: voice {tot:+.0f}'); print('\n'.join(out), flush=True)
    for k, v in old.items(): setattr(C, k, v)
def live(harm, seed):
    cat = []
    def watch(t, ws, acts): cat.append([torch.cat([getattr(w, 'log')[-1][j] for w in ws]) for j in range(5)] + [torch.cat([w.alive for w in ws])])
    _, Z = Y.lives(E.named(TH), [(KIND, N)], OP, seed, act=True, floors=(0., .2), harm=harm, rec=True, T=64, watch=watch); X, a, LP, V, R, mk = Z[:6]
    n = N; rows, at = [], 0
    for j in range(2): c_ = n * (j + 1) // 2 - n * j // 2; rows.append((torch.arange(M)[:, None] * n + at + torch.arange(c_)).flatten()); at += c_
    back = torch.cat(rows).to(DEV).argsort(); eats, first, nth, since, way, alive = (torch.stack([r[j][back].view(M, n) for r in cat], 1) for j in range(6)); al = (mk & 1) > 0
    adv = E.gae(R, V, mk, .95, .95, torch.ones_like(R)); m_ = al.float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); sd = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); A = (adv - mu) / torch.maximum(sd, torch.full_like(sd, S0))
    was = torch.full_like(first[:, :1], -1); f0, n0 = torch.cat([was, first[:, :-1]], 1), torch.cat([was, nth[:, :-1]], 1); fresh = (first >= 0) & ~((f0 >= 0) & (nth == n0)) & al; ok_t = torch.zeros_like(fresh); ok_t[:, :52] = True; later = fresh & (nth >= 1) & ok_t; return A, later, first, way, eats, sd[:, 0, 0]
for s in ARG[3:] or ['']: one(s)
