"""many days of the same sitting at once: how often does the child go first for the thing I called?  python parent/days.py BRAIN DAYS -> per word, by voice true / off / wrong name"""
import sys; F, N = sys.argv[1], int(sys.argv[2]); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y, room8n as R8, eye8, talk
from torch.nn import functional as f_
J, DEV, OP = Y.J, Y.DEV, 1901858568; COL = ['red', 'blue', 'yellow']; WORD = ['moloo', 'keeto', 'bola']; WID = torch.tensor([0, 1, 3], device=DEV)
@torch.no_grad()
def run(way, T=64, op=OP):
    g = torch.Generator(device=DEV).manual_seed(12); w = R8.W8(N, g, True); i = w.i; w.base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]], device=DEV).expand(N, 3, 3).clone()); w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = 0.
    st = J.fresh(1, N, opts=op); felt = torch.zeros(N, 17, device=DEV); V = talk.voices()[1]; mean = torch.zeros(N, 8, device=DEV); cnt = torch.zeros(N, 1, device=DEV); met = torch.full((N,), -1, device=DEV); named = torch.zeros(N, 3, device=DEV); ok = torch.zeros(3, device=DEV); al_ = torch.zeros(3, device=DEV); p = J.load([F]); half = [[0., 0.], [0., 0.]]
    for t in range(T):
        call = t >= 10 and (t - 10) % 4 == 0
        if call: w.role = (w.role + 1 + torch.randint(0, 2, (N, 1), generator=g, device=DEV)) % 3
        food = (w.role == 0).float().argmax(1); w.sense(); who = food if call else met; say = torch.randint(0, 3, (N,), generator=g, device=DEV) if way == 'wrong' else who; on = (who >= 0) & (way != 'off'); x = V[WID[say.clamp(min=0)], torch.randint(0, 9, (N,), generator=g, device=DEV)]
        cnt += on[:, None]; mean = torch.where(on[:, None], mean + (x - mean) / cnt.clamp(min=1), mean); snd = 1.4 * f_.normalize(x - mean * (cnt >= 2), dim=1) * on[:, None]; lamp = torch.full((N,), float(call and way != 'off'), device=DEV); ev = lambda z: z.view(1, N, *z.shape[1:]).float(); o = w.o.clone(); alive = w.alive.clone()
        lg, _, _, st = J.beat(p, ev(w.look), ev(w.store), ev(lamp), ev(snd), ev(felt), st, op); a = lg.reshape(N, 4).argmax(1); look = w.look.clone(); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, r, alive); met = torch.where(e < 3, o[i, e.clamp(max=2)], -1)
        if call: q = (met == food) & alive; ok += f_.one_hot(food, 3)[q].sum(0); al_ += f_.one_hot(food, 3).sum(0); h = half[t >= 36]; h[0] += q.sum().item(); h[1] += N
    return (ok / al_).tolist(), ok.sum().item() / al_.sum().item(), half[0][0] / half[0][1], half[1][0] / half[1][1], w.alive.float().mean().item()
if __name__ == '__main__':
    for way in ('true', 'off', 'wrong'): a, m, h0, h1, al = run(way); print(f'{way:6s} right at a call {m:.2f} | ' + ' '.join(f'{n} {x:.2f}' for n, x in zip(WORD, a)) + f' | first half {h0:.2f} second half {h1:.2f} | alive at the end {al:.2f}', flush=True)
