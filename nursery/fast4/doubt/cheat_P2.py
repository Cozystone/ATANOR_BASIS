"""room P, second try: one trace of eight numbers with a little more sense"""
from cheat_P import *
class Tr(B):
    """one trace.  cent: the look against the mean of the three in view (kept from the look before); first: a thing already touched in this scene adds nothing; sign: +1 paid / 0 or -y otherwise; eta: mend the error instead of adding"""
    cent, first, vals, eta, stay = False, False, None, 0., True
    def wipe(s): s.W = torch.zeros(s.n, 8); s.mean = torch.zeros(s.n, 8); s.done = torch.zeros(s.n, 3, dtype=torch.bool); s.look = torch.zeros(s.n, 3, 8)
    def act(s, x):
        look, b, fl, e, a, f = parts(x); touched = e[:, :3].sum(1) > 0; k = e[:, :3].argmax(1); again = s.done[s.i, k] & touched
        y = f if s.vals is None else torch.where(f > 0, s.vals[0], torch.where(f > -1.2, s.vals[1], s.vals[2])); v = (fl - s.mean if s.cent else fl) * touched[:, None]; on = touched & ~(again if s.first else torch.zeros_like(again))
        if s.eta: y = y - (s.W * v).sum(1); v = s.eta * v / ((v * v).sum(1, keepdim=True) + 1e-9)
        s.W = s.W + (y * on)[:, None] * v; s.done[s.i[touched], k[touched]] = True
        new = (look - s.look).abs().sum((1, 2)) > 1e-6; s.done = s.done & ~new[:, None]; s.look, s.mean = look.clone(), look.mean(1)
        z = (look * s.W[:, None]).sum(2); lost = s.done & ~((look - fl[:, None]).abs().sum(2) < 1e-6); fed = ((look - fl[:, None]).abs().sum(2) < 1e-6) & (f > 0)[:, None]; just = ((look - fl[:, None]).abs().sum(2) < 1e-6) & (f <= 0)[:, None]
        return (z + 1e6 * fed - 1e3 * just + 1e-6 * s.r(s.n, 3)).argmax(1)
if __name__ == '__main__':
    V1, V2, V3 = (1., 0., -1.), (1., -.5, -1.), (1., -1., -1.)
    for k, c in {'sum, stays on what fed': Tr, 'sum of signs, each thing once': mk(Tr, vals=V1, first=True), 'fed or not (+1 / -1), each thing once': mk(Tr, vals=V3, first=True), '+1 -.5 -1, once': mk(Tr, vals=V2, first=True), 'against the scene, feelings': mk(Tr, cent=True), 'against the scene, feelings, once': mk(Tr, cent=True, first=True), 'against the scene, signs, once': mk(Tr, cent=True, first=True, vals=V1), 'against the scene, fed or not, once': mk(Tr, cent=True, first=True, vals=V3), 'against the scene, +1 -.5 -1, once': mk(Tr, cent=True, first=True, vals=V2),
        'mends the error .2, looks as they are': mk(Tr, eta=.2, vals=V1), 'mends the error .4, looks as they are': mk(Tr, eta=.4, vals=V1), 'mends the error .2, against the scene': mk(Tr, eta=.2, vals=V1, cent=True), 'mends the error .4, against the scene': mk(Tr, eta=.4, vals=V1, cent=True)}.items(): say(k, room_P(c, N, SEED))
