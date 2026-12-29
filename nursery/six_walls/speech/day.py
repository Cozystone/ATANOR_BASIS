"""One day of the home with the food let loose, measured a second time from the rules alone (12-30, speech; asked by the seat of life, whose program and numbers were not read).
Copies of maker/life_now.pt, processor only.  Three flocks side by side in one program: A food runs out once in 30 touches, naps | B as the home is now (food never moves by itself), naps | C as A but without naps.
Rules taken from parent/home.py: one look a step, the mobile names the thing just touched, after every 300 looks without a visitor the thinking core is laid blank.  Day 86400 looks; then a visitor: every tenth look the food is moved and its true name called at that very look, 24 times."""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, 'day.json'); DAY = int(sys.argv[1]) if len(sys.argv) > 1 else 86400
from inner import J, OP; import torch, glob, re, numpy as np, eye8, ear as Ea; from torch.nn import functional as F
torch.set_num_threads(3); torch.set_grad_enabled(False); assert str(J.DEV) == 'cpu'
D_ = [(int(re.search(r'_w(\d+)_', f)[1]), Ea.shape(Ea.load(f))) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; V = torch.tensor(np.stack([np.stack([x for w, x in D_ if w == k]) @ Ea.MIX[:, :8] for k in range(12)]), dtype=torch.float32)
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); WID = torch.tensor([0, 1, 3]); PAY = torch.tensor([.3, 0., -.1])
BASE = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); C = 24; n = 3 * C; i = torch.arange(n); flock = i // C; haz = torch.tensor([1 / 30, 0., 1 / 30])[flock]; naps = torch.tensor([True, True, False])[flock]; g = torch.Generator().manual_seed(1230)
st = tuple(x.expand(x.shape[0], n, *x.shape[2:]).clone() for x in Z['st']); felt = Z['felt'].expand(n, 17).clone(); mean = Z['mean'][None].expand(n, 3, 8).clone(); heard = torch.tensor(Z['heard'])[None].expand(n, 3).float().clone(); o = Z['o'].expand(n, 3).clone(); role = Z['role'].expand(n, 3).clone(); store = Z['store'].expand(n).clone()
f = Z['felt'][0]; e0 = int(f[8:12].argmax()) if f[8:12].sum() > 0 else 3; met = torch.full((n,), int(Z['o'][0, e0]) if e0 < 3 else -1); u = lambda x: x[None].float()
def look(call=None):      # call: the thing whose name a visitor calls (None: nobody)
    global st, felt, store, role, met
    said = met if call is None else call; on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (n,), generator=g)]; heard[i[on], k[on]] += 1; mean[i[on], k[on]] += (x[on] - mean[i[on], k[on]]) / heard[i[on], k[on]].clamp(max=20)[:, None]
    kn = heard > 0; k_ = heard.sum(1).clamp(max=60)[:, None]; m_ = (mean * kn[..., None]).sum(1) / kn.sum(1)[:, None]; snd = 1.4 * F.normalize(x - (20 * M0 + k_ * m_) / (20 + k_), dim=1) * on[:, None]
    see = BASE[o]; lg, _, _, st = J.beat(P, u(see), u(store), u(torch.full((n,), float(call is not None))), u(snd), u(felt), st, OP); a = lg[0].argmax(1); t = a < 3; j = a.clamp(max=2)
    thing = o[i, j]; dv = PAY[role[i, thing]] * t; store = (store + dv - .05).clamp(.2, 1.); one = F.one_hot(a, 4).float(); felt = torch.cat([see[i, j] * t[:, None], one, one, dv[:, None] * 10], 1); ate = t & (role[i, thing] == 0); hurt = t & (role[i, thing] == 2); met = torch.where(t, thing, -1)
    turn = (torch.rand(n, generator=g) < haz) & t; role = torch.where(turn[:, None], (role + 1 + torch.randint(0, 2, (n, 1), generator=g)) % 3, role); return ate, hurt, turn, ~t
by = lambda x: [round(float(x[flock == k].float().mean()), 3) for k in range(3)]; lo = lambda x: [round(float(x[flock == k].float().min()), 3) for k in range(3)]
t0 = time.time(); S = torch.zeros(6, n); since = torch.full((n,), -1); waits = [[], [], []]; hour = []; H_ = torch.zeros(n); after = torch.zeros(2, n); empty_run = torch.zeros(n); worst = torch.zeros(n); nap_at = 0
for s in range(1, DAY + 1):
    if s % 300 == 0: st = (torch.where(naps[None, :, None], torch.zeros_like(st[0]), st[0]), *st[1:])
    ate, hurt, turn, rest = look(); S += torch.stack([store, ate, hurt, turn, rest, store <= .2001]).float(); H_ += store; found = (since >= 0) & ate
    for k in range(3): waits[k] += (since[found & (flock == k)] + 1).tolist()
    since = torch.where(turn, 0, torch.where(ate, -1, torch.where(since >= 0, since + 1, since))); empty_run = torch.where(store <= .2001, empty_run + 1, 0.); worst = torch.maximum(worst, empty_run)
    if s % 300 < 60: after += torch.stack([store, torch.ones(n)])
    if s % max(1, DAY // 24) == 0: hour.append(by(H_ / max(1, DAY // 24))); H_ = torch.zeros(n); print('hour', len(hour), 'belly A B C', hour[-1], round(time.time() - t0), 's', flush=True)
S /= DAY; q = lambda w: dict(median=float(np.median(w)), nine_in_ten=float(np.quantile(w, .9)), longest=float(np.max(w)), times=len(w)) if len(w) else None
R = dict(looks=DAY, copies=C, belly=by(S[0]), belly_lowest_copy=lo(S[0]), ate=by(S[1]), hurt=by(S[2]), moves_a_day=[round(x * DAY, 1) for x in [float(S[3][flock == k].mean()) for k in range(3)]], rest=by(S[4]), empty=by(S[5]), belly_in_the_60_looks_after_a_nap_time=by(after[0] / after[1]), longest_empty_run=[int(worst[flock == k].max()) for k in range(3)], looks_until_fed_again=[q(w) for w in waits], hours=hour)
# the visitor
hit, first = [], []
for v in range(24):
    food = (role == 0).long().argmax(1); new = (food + 1 + torch.randint(0, 2, (n,), generator=g)) % 3; stood = met == food; role = (torch.arange(3)[None] - new[:, None]) % 3; before = new.clone(); look(call=new); hit.append(met == before); first.append(stood)
    for _ in range(9): look()
hit, first = torch.stack(hit), torch.stack(first); R['called: went there at once'] = dict(second_to_last=by(hit[1:].float().mean(0)), first=by(hit[0]), lowest_copy=lo(hit[1:].float().mean(0)), standing_at_the_old_food=by(first[1:].float().mean(0)), by_name=None)
R['seconds'] = round(time.time() - t0); json.dump(R, open(OUT, 'w'), indent=1); print(json.dumps(R, indent=1))
