"""seat maker, 12-30, wall 4: how the body finds out where its hands go.  Nobody tells it a posture.  It looks at the table, wishes for one of the things it sees (by lot), stretches an arm, and notes only what truly happened: "that one, which I saw THERE, was met by THIS arm when I had told it SO".
At first it flails; the surer it is of a place, the less it strays from what it knows.  What it met is always a true lesson, whether or not it was the thing wished for.
The hand's knowledge is two small nets: where in the picture (middle and size of the patch) -> for each arm the three joints at which it met something seen there; and, from how its own reaches ended, how sure each arm is to meet it when told to go that far, or a little beyond (a hand told only to where it first felt a thing stops short of it one time in seven).
python hand.py DICE ROUNDS TRIES  -> hand_DICE.pt and the curve: of those it reached for, how many did it meet first"""
import sys, os, copy, time, numpy as np, torch, torch.nn as nn; from torch.nn import functional as F; import arms as A
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; EYE = HERE + '../eye/'; MID, WID = torch.tensor(A.LO + A.HI).float() / 2, torch.tensor(A.HI - A.LO).float() / 2
ONLY = os.environ.get('FLAIL') == '1'      # a rival body that never aims, only flails
CHOOSE = os.environ.get('CHOOSE', 'lot')      # which of the things it reaches for: lot | surest (the one it itself foretells it would most likely meet) | growing (where its reaches have lately got better the most)      (12-30, asked for by ga)
def choose(b, who, lot, hand, past):      # b: n x 3 x 4 patches; past: rounds of (place, met what it wished)
    n = len(b); ok = who >= 0; near = lambda q, w: np.exp(-((q[:, None] - w[None]) ** 2).sum(2) / 2 / 17. ** 2); mid = (b[..., :2] + b[..., 2:]).reshape(-1, 2) / 2      # 17 dots are about 5 cm
    if CHOOSE == 'lot' or len(past) < (1 if CHOOSE == 'surest' else 2): return lot
    if CHOOSE == 'surest': v = hand.reach(b.reshape(-1, 4))[1].max(1).reshape(n, 3)
    else:
        k = max(1, min(4, len(past) // 2)); r = []
        for part in (past[-k:], past[-2 * k:-k]): w, o = (np.concatenate([x[j] for x in part]) for j in (0, 1)); g = near(mid, w); r.append((g @ o) / (g.sum(1) + 1))
        v = (r[0] - r[1]).reshape(n, 3)
    v = np.where(ok, v + 1e-9 * (np.arange(3)[None] == lot[:, None]), -9.); return v.argmax(1)
class Hand(nn.Module):
    def __init__(s): super().__init__(); s.net = nn.Sequential(nn.Linear(4, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 6)); s.sure = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 2))
    def post(s, x): return s.net(x).view(-1, 2, 3)
    def how(s, x, y): return s.sure(torch.cat([x, (y[:, None] - 1.12) * 8], 1))
    @torch.no_grad()
    def reach(s, b):      # -> what each arm would be told (n 2 3), how sure each is (n 2): each arm at the pressing-on it is surest of
        x = where(b); g = s.post(x) * WID + MID; q = torch.stack([s.how(x, torch.full((len(x),), y)) for y in PRESS], 2).sigmoid(); v, k = q.max(2); y = torch.tensor(PRESS)[k][..., None]; r = torch.tensor(A.REST).float(); return (r + y * (g - r)).numpy(), v.numpy(), g.numpy(), y[..., 0].numpy()
PRESS = (1., 1.05, 1.1, 1.15, 1.2, 1.25)
def where(b): b = torch.as_tensor(np.asarray(b)).float(); return torch.stack([(b[:, 0] + b[:, 2]) / A.W - 1, (b[:, 1] + b[:, 3]) / A.H - 1, (b[:, 2] - b[:, 0]) / 24 - 1, (b[:, 3] - b[:, 1]) / 24 - 1], 1) * torch.tensor([2., 2., 1., 1.])
def spot(p):      # where each thing on the table is seen (only to say which patch was the one met: the nursery has always told the child which of the things in view its hand is on)
    q = p[..., :2]; c = np.array([0, -.42, .62]); f = np.array([0, .02, 0.]) - c; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(-f, x); v = np.concatenate([q, np.full(q.shape[:-1] + (1,), A.HALF)], -1) - c; k = A.H / 2 / np.tan(np.radians(21)); return np.stack([A.W / 2 + k * (v @ x) / (v @ f), A.H / 2 - k * (v @ y) / (v @ f)], -1)
def looks_at(a, films, n):      # n fresh tables with real things on them -> places, patches, which patch is which thing
    P = a.places(n); B = np.zeros((n, 3, 4)); who = np.full((n, 3), -1); S = spot(P)
    for i in range(n):
        f, t = a.r.integers(len(films)), a.r.integers(8); b = A.things(a.picture(P[i], [films[f, j, t] for j in range(3)]), a.bare); m = (b[:, :2] + b[:, 2:]) / 2
        for j in range(len(b)): d = np.linalg.norm(S[i] - m[j], axis=1); B[i, j] = b[j]; who[i, j] = d.argmin() if d.min() < 12 else -1
    return P, B, who
def judge(a, hand, seen, noise=0.):      # reach for one of the patches (by lot), with the arm it is surer of
    P, B, who, pick = seen; n = len(P); i = np.arange(n)
    g, s, _, y = hand.reach(B[i, pick]); arm = s.argmax(1); hit, _ = a.stretch(P, arm, np.clip(g[i, arm], A.LO - .5, A.HI + .5)); want = who[i, pick]; ok = want >= 0; return float((hit == want)[ok].mean()), float((hit >= 0).mean()), float(y[i, arm].mean()), arm
if __name__ == '__main__':
    DICE, ROUNDS, TRIES = (int(x) for x in sys.argv[1:4]); torch.manual_seed(DICE); torch.set_num_threads(4); a = A.Arms(TRIES, DICE); films = np.load(EYE + 'l2_pic.npy', mmap_mode='r'); test = A.Arms(512, 999); P, B, who = looks_at(test, films, 512); pick = np.array([test.r.choice(np.where(w >= 0)[0]) for w in who]); seen = (P, B, who, pick); hand = Hand(); calm = copy.deepcopy(hand); opt = torch.optim.Adam(hand.parameters(), 2e-3); X, Y, Q, OB, OA, OK, OY = ([] for _ in range(7)); t0 = time.time(); past = []; NAME = 'flail' if ONLY else 'hand' if CHOOSE == 'lot' and not os.environ.get('NAME') else os.environ.get('NAME') or CHOOSE; print(time.strftime('%F %T'), 'chooses by', CHOOSE, '| of 512 tables: things seen a table', (who >= 0).sum(1).mean().round(3), '| the newborn hand meets the wished one: %.3f (anything: %.3f)' % judge(test, hand, seen)[:2], flush=True)
    for u in range(ROUNDS):
        P, B, who = looks_at(a, films, TRIES); n = TRIES; i = np.arange(n); pick = np.array([a.r.choice(np.where(w >= 0)[0]) if (w >= 0).any() else 0 for w in who]); pick = choose(B, who, pick, calm, past); b = B[i, pick]
        told_, s, g, y = calm.reach(b); arm = np.where(a.r.random(n) < .3, a.r.integers(0, 2, n), s.argmax(1)); sure = s[i, arm] if u else np.zeros(n); flail = a.r.random(n) < (1 - sure) * .5 if u and not ONLY else np.ones(n, bool); y = np.where(a.r.random(n) < .5, a.r.uniform(1, 1.25, n), y[i, arm]); goal = np.where(flail[:, None], A.LO + a.r.random((n, 3)) * (A.HI - A.LO), A.REST + y[:, None] * (g[i, arm] - A.REST) + a.r.normal(size=(n, 3)) * (.03 + .2 * (1 - sure))[:, None]); goal = np.clip(goal, A.LO - .5, A.HI + .5)
        hit, told = a.stretch(P, arm, goal); met = np.array([np.where(who[k] == hit[k])[0][0] if hit[k] >= 0 and (who[k] == hit[k]).any() else -1 for k in range(n)]); m_ = met >= 0
        past.append(((b[:, :2] + b[:, 2:])[~flail] / 2, (met == pick)[~flail].astype(float))); X.append(where(B[i[m_], met[m_]])); Y.append(torch.tensor(told[m_]).float()); Q.append(torch.tensor(arm[m_])); own = ~flail; OB.append(where(b[own])); OA.append(torch.tensor(arm[own])); OK.append(torch.tensor((met == pick)[own]).float()); OY.append(torch.tensor(y[own]).float()); x, yy, q = torch.cat(X), torch.cat(Y), torch.cat(Q); ob, oa, ok, oy = (torch.cat(z[-8:]) for z in (OB, OA, OK, OY))
        for _ in range(300):
            k = torch.randint(0, len(x), (256,)); g_ = hand.post(x[k])[torch.arange(256), q[k]]; loss = F.smooth_l1_loss(g_, (yy[k] - MID) / WID)
            if len(ob): k = torch.randint(0, len(ob), (256,)); loss = loss + .1 * F.binary_cross_entropy_with_logits(hand.how(ob[k], oy[k])[torch.arange(256), oa[k]], ok[k])
            opt.zero_grad(); loss.backward(); opt.step(); [c.data.lerp_(h.data, .01) for c, h in zip(calm.parameters(), hand.parameters())]
        w, any_, y_, arm_ = judge(test, calm, seen); print(time.strftime('%T'), f'tries {(u + 1) * TRIES:5d} (about {(u + 1) * TRIES * 1.24 / 60:.0f} minutes of a life) own touches {len(x):5d} | reaches for a thing and meets it first: {w:.3f} (anything {any_:.3f}) | left arm used {float((arm_ == 0).mean()):.2f} | pressed on by {y_:.2f} | {time.time() - t0:.0f} s', flush=True); torch.save(calm.state_dict(), HERE + f'{NAME}_{DICE}.pt'); np.savez(HERE + f'{NAME + "_touch" if NAME != "hand" else "touch"}_{DICE}.npz', x=x.numpy(), told=yy.numpy(), arm=q.numpy())
