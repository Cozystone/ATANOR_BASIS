"""seat maker, 12-30 05:45, for the flock and its mother (life_home/home_life8.py, home_flock2.py): the wooden table as one outing among the others, letter 탁.  ROOMFILES=..,table_room and this folder on the road; in the flock one line more, right after a room is made:   hasattr(w, 'bodies') and w.bodies(ix)      (which copies sit at it)
On the processor (the flock): true pictures and true arms, one body a copy for its whole life (body.py), and the ear that goes with the table (outing.py, 08:32: ONE LINE MORE in one_child.Being.look, w.pull; EYE=old: the eye of films only).  env COPIES (else counted from ARMS), GROWN=file of bodies to begin with (body_g1.pt; without it they are newborn), PRACTISE=steps after every visit (20; 0: the bodies stay as they are), BODIES=file they are written to every tenth visit.
On the card (the mother's exams): the same room in codes only: film scenes nobody met (e2_), 17 words and 60 people never lived with, the hand landing where it wishes at .965.
While a copy's hands are not sure yet, step() gives right = -1: nothing is learnt from the act."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; HERE in sys.path or sys.path.append(HERE)
import numpy as np, torch, infant2 as I, room8n, roomN
from infant2 import DEV, K
LETTER = '탁'; I.FLOOR[LETTER] = .5
if str(DEV).startswith('cpu'):
    import body, outing; COPIES = int(os.environ.get('COPIES') or len(os.environ['ARMS'].split(';'))); G = os.environ.get('GROWN'); PRACTISE = int(os.environ.get('PRACTISE', 20)); m_ = torch.load(G if '/' in G or os.path.sep in G else HERE + G, map_location='cpu', weights_only=False)['n'] if G else 1
    B = body.Body(COPIES, int(os.environ.get('BODYDICE', 1)), grown=G, who=[i % m_ for i in range(COPIES)] if G else None, cap=200 if PRACTISE else 1, pairs=400 if PRACTISE else 1); B.frozen = not PRACTISE; DONE = []; EARS = outing.Ears(COPIES); os.environ.get('EYE') == 'old' or outing.new_eye(B)
    class Table(outing.outing(B, EARS)):
        def step(s, a):
            out = super().step(a)
            if s.t % 64 == 0:
                B.learn(PRACTISE); DONE.append({k: x.copy() for k, x in s.count.items()}); f = os.environ.get('BODIES')
                if f and len(DONE) % 10 == 0: torch.save(dict(body=B.keep(), ears=EARS.keep(), told=DONE[-200:]), f + '.part'); os.replace(f + '.part', f); open(f + '.txt', 'a', encoding='utf-8').write(f"{time.strftime('%T')} visit {len(DONE)} | {body.tale(DONE[-10:], np.mean([len(c['asked']) for c in DONE[-10:]]))} | ready {''.join('.+'[int(x)] for x in B.ready)}\n")
            return out
else:
    q_ = np.load(HERE + '../eye/codes_e2_eye_t21.pt.npz'); FZ, FL = torch.from_numpy(q_['z']).float().to(DEV), torch.from_numpy(q_['l']).long().to(DEV); GOOD = torch.where(FL.amin(1) >= 12)[0]
    def voices():
        q = np.load(HERE + '../ear/voices_one.npz'); ok = q['ok'] & np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']); W = q['word']; rows = [np.where((W == w) & ok)[0] for w in np.unique(W[ok])]; C = np.zeros((len(rows), max(map(len, rows)), 8), np.float32)
        for i, r in enumerate(rows): C[i, :len(r)] = q['z'][r]
        return torch.from_numpy(C).to(DEV), torch.tensor([len(r) for r in rows], device=DEV)
    C8, NC = voices()
    class Table(I.WORLDS['9']):
        def start(s): super().start(); s.f = GOOD[s.ri(len(GOOD), s.n)]; s.end = FL[s.f].amin(1).clamp(max=FZ.shape[2]) - 1; s.at = (s.r(s.n) * (s.end + 1)).long(); s.word = torch.rand(s.n, len(NC), generator=s.g, device=DEV).argsort(1)[:, :3]
        def sense(s):
            x = (s.at + s.ri(9, s.n) - 4).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0); s.base = FZ[s.f, :, s.at]; met = s.met.clone(); super().sense(); on = s.sound.abs().sum(1) > 0; said = torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met).clamp(min=0); w = s.word[s.i, said]; s.sound = 1.4 * C8[w, (s.r(s.n) * NC[w]).long()] * on[:, None]
        def eff(s, a): miss = (s.r(s.n) > .965) & (a < K); return torch.where(miss, torch.where(s.r(s.n) < .5, s.ri(K, s.n), torch.full_like(a, K)), a)
I.WORLDS[LETTER] = Table
