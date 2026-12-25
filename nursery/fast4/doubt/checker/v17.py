# what can be reached in the exam form (one look a second, belly held at .2) with NO memory of one's own, if the designer's two notebooks are read: the map of where each act led last (gift 1) and what the second sheet's stamp still holds of the look before (gift 256: the looks of the two things not touched, summed; the lamp)?
# A habit is a small net of the one look and the notebooks, the same in every life; it is taught the right act at every look of its own lives (imitation, repeated), then climbs on the right answers at the questions.  Original rooms (infant2, rooms4, roomsK), processor.
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR, NUR + '/fast4']; ARG, sys.argv = sys.argv[1:], sys.argv[:1]; os.chdir(NUR)
import torch; from torch import nn; import plain_5 as J
from plain_5 import I
torch.set_num_threads(6); K = 3; ROOM, KIND = ARG[0], ARG[1]; torch.manual_seed(int(os.environ.get("TS", 5)))      # KIND: any of the letters m (map) s (the look before)
HELDTEST = [False]; FORM = os.environ.get('TRAIN', 'lived')      # the habit is found in the LIVED form of the room (in room D: any of the 24 wirings), so that it knows nothing of what only the exam holds; it is then tried in the exam form
def new(room, n, seed, exam=False, alone=False):
    I.Base.floor = 0. if alone else .2; I.WH.say = 'true'; g = torch.Generator().manual_seed(seed); w = I.WORLDS[room](n, g, exam or FORM == 'exam')
    if room == 'D' and not exam and FORM != 'exam': w.wire = I.PERMS[torch.randint(0, 24, (n,), generator=g)]
    return w
def feats(w, mem):
    """one look: how like each thing is to the one just touched, what was felt, belly, lamp, how long each look is (empty places), place and act just used; the notebooks if given"""
    look = w.look.float(); f = [(look * mem['felt'][:, None, :8]).sum(2), mem['felt'][:, 8:17], w.store.float()[:, None], w.lamp.float()[:, None], look.norm(dim=2)]
    f += [f[0] * mem['felt'][:, 16:17]]
    if 's' in KIND: f += [(look * mem['others'][:, None]).sum(2), mem['lamp'][:, None], (look * mem['others'][:, None]).sum(2) * mem['felt'][:, 16:17]]
    if 'm' in KIND: f += [mem['map'].flatten(1), mem['tried']]
    return torch.cat(f, 1)
def run(net, n, seed, eps=0., sample=False, keep=False, exam=False, alone=False):
    w = new(ROOM, n, seed, exam, alone or bool(os.environ.get("FREE")) and not HELDTEST[0]); i = torch.arange(n); mem = dict(felt=torch.zeros(n, 17), others=torch.zeros(n, 8), lamp=torch.zeros(n), map=torch.zeros(n, 4, 4), tried=torch.zeros(n, 4)); g = torch.Generator().manual_seed(seed + 9); hit = torch.zeros(n); ask = torch.zeros(n); F, Y, Q, AC, OK = [], [], [], [], []; cell = torch.zeros(4, 2); lampwas = None
    for t in range(64):
        w.sense(); al = w.alive.float(); f = feats(w, mem); lg = net(f) if net else torch.zeros(n, 4); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0] if sample else lg.argmax(1); a = torch.where(torch.rand(n, generator=g) < eps, torch.randint(0, 4, (n,), generator=g), a); best = w.best; lab = (w.wire == best[:, None]).long().argmax(1) if ROOM == 'D' else best
        look, lamp = w.look.float().clone(), w.lamp.float().clone(); would = w.probe.clone(); r, e, ok, pr, _ = w.step(a); hit += (ok & pr).float(); ask += would.float() if (alone or bool(os.environ.get("FREE")) and not HELDTEST[0]) else pr.float()
        if ROOM == 'R':
            if lampwas is not None:
                sw = pr & ((lamp > .5) != (lampwas > .5))
                for c in range(4): z_ = sw & ((lamp > .5) == bool(c & 1)) & ((best == 3) == bool(c & 2)); cell[c, 0] += (ok & z_).sum(); cell[c, 1] += z_.sum()
            lampwas = lamp
            run.cells = cell[:, 0] / cell[:, 1].clamp(min=1)
        if keep: F.append(f); Y.append(lab); Q.append(pr); AC.append(a); OK.append(ok)
        on = (e < K).float(); z = torch.cat([look, torch.zeros(n, 1, 8)], 1); mem = dict(felt=J.felt_of(look, e, a, r.float(), al), others=(look.sum(1) - z[i, e]) * al[:, None], lamp=lamp * al, map=mem['map'].clone(), tried=mem['tried'].clone()); mem['map'][i, a] = torch.eye(4)[e]; mem['tried'][i, a] = 1.
    q = hit.sum() / ask.sum(); se = ((hit - q * ask) ** 2).sum().sqrt() / ask.sum(); return (float(q), float(se)) + ((torch.stack(F), torch.stack(Y), torch.stack(Q), torch.stack(AC), torch.stack(OK)) if keep else ())
t0 = time.time(); w = new(ROOM, 4, 1); w.sense(); m0 = dict(felt=torch.zeros(4, 17), others=torch.zeros(4, 8), lamp=torch.zeros(4), map=torch.zeros(4, 4, 4), tried=torch.zeros(4, 4)); d = feats(w, m0).shape[1]
net = nn.Sequential(nn.Linear(d, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 4)); opt = torch.optim.Adam(net.parameters(), 3e-3); buf = []; n = 4096; best = (0., None)
with torch.no_grad(): _, _, F, Y, Q, _, _ = run(None, n, 10, eps=1., keep=True); buf.append((F.flatten(0, 1), Y.flatten()))
for it in range(24):
    for g in opt.param_groups: g['lr'] = 3e-3 * (1 - it / 24) + 2e-4
    X, T = torch.cat([b[0] for b in buf[-5:]]), torch.cat([b[1] for b in buf[-5:]])
    for s in range(150): b = torch.randint(0, len(X), (4096,)); l = nn.functional.cross_entropy(net(X[b]), T[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): q, _, F, Y, Q, _, _ = run(net, n, 100 + it, eps=.03, keep=True)
    buf.append((F.flatten(0, 1), Y.flatten()))
    if it >= 12:
        with torch.no_grad(): q, _ = run(net, 12000, 5000)
        if q > best[0]: best = (q, {k: v.clone() for k, v in net.state_dict().items()})
im = best[0]; net.load_state_dict(best[1]); opt = torch.optim.Adam(net.parameters(), 5e-4); val = nn.Sequential(nn.Linear(d, 96), nn.Tanh(), nn.Linear(96, 1)); ov = torch.optim.Adam(val.parameters(), 3e-3); GAM = float(os.environ.get('GAMMA', .8))
for it in range(int(ARG[2]) if len(ARG) > 2 else 120):      # climbing on the right answers at the questions (every other look counts a tenth)
    with torch.no_grad(): _, _, F, Y, Q, AC, OK = run(net, n, 20000 + it, sample=True, keep=True); R = OK.float() * (1. if os.environ.get('ALL') else Q.float() + .1 * (~Q).float()); G = torch.zeros(n); Gs = []; 
    for t in reversed(range(64)): G = R[t] + GAM * G; Gs.append(G)
    Gs = torch.stack(Gs[::-1]); X, A_, G_ = F.flatten(0, 1), AC.flatten(), Gs.flatten(); b0 = val(X)[:, 0]
    for _ in range(4): b = torch.randint(0, len(X), (16384,)); lv = ((val(X[b])[:, 0] - G_[b]) ** 2).mean(); ov.zero_grad(); lv.backward(); ov.step()
    adv = (G_ - b0.detach()); adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    with torch.no_grad(): lp0 = net(X).log_softmax(1).gather(1, A_[:, None])[:, 0]
    for _ in range(6):
        b = torch.randint(0, len(X), (32768,)); lp = net(X[b]).log_softmax(1); r_ = (lp.gather(1, A_[b][:, None])[:, 0] - lp0[b]).exp(); l = -torch.minimum(r_ * adv[b], r_.clamp(.8, 1.25) * adv[b]).mean() + .003 * (lp.exp() * lp).sum(1).mean(); opt.zero_grad(); l.backward(); opt.step()
    if it % 10 == 9:
        with torch.no_grad(): q, _ = run(net, 12000, 5000)
        if q > best[0]: best = (q, {k: v.clone() for k, v in net.state_dict().items()})
net.load_state_dict(best[1])
HELDTEST[0] = True
with torch.no_grad(): q0, _ = run(net, 40000, 778); q, se = run(net, 40000 if ROOM != 'G' else 120000, 777, exam=True); cells = getattr(run, 'cells', None); qa, sa = run(net, 40000, 779, exam=True, alone=True) if ROOM != 'N' else (float('nan'), 0.); torch.save(dict(net=net.state_dict(), d=d), f"{NUR}/tmp/g3doubt/checker/lk/habit_{ROOM}_{KIND.replace('-', 'one')}_{FORM}{'_all' if os.environ.get('ALL') else ''}_{os.environ.get('TS', 5)}{'free' if os.environ.get('FREE') else ''}.pt")
print(f"room {ROOM} | {dict(m='with the map', s='with the look before', ms='with the map and the look before').get(KIND, 'the one look only'):34s} | right {q:.3f} (se {se:.4f}) in the exam form, belly held; nobody holding it {qa:.3f} (se {sa:.4f}); {q0:.3f} in the form it was found in, taught only {im:.3f} | {time.time() - t0:.0f} s" + (' | the four lamp cases ' + ' '.join(f'{float(x):.2f}' for x in cells) if ROOM == 'R' else ''), flush=True)
