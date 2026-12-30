# m3 said: what costs her most at the table is that things get lost for a while (.53 > .71 were nothing lost).  But part of that is MY doing: when one of three is not found, the others are pushed together from the left, so that a thing changes its place because ANOTHER one was lost.  In no room of her childhood does that happen, and nothing in the world does it.  Here a thing keeps its place of the three as long as it stands there; what is lost leaves its place empty (as a thing not yet known does in her childhood).  Nothing is given that she did not see.
# Written before (09:43): a good part of the .18 comes back, .05 or more.
exec(compile(open('WORK/maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), globals()); torch.set_num_threads(3); import time; t0 = time.time()
L0, Q0 = Td.bank('live'); bank0 = Td.bank; P = stack(BIRTHS); T_, G_ = L0.shape[:2]; on = L0.abs().sum(3) > 0
place = torch.stack([(((Q0 == k) & on).float() * torch.arange(3.)).sum(2).sum(0) / ((Q0 == k) & on).float().sum(2).sum(0).clamp(min=1) for k in range(3)], 1).argsort(1)      # tables x 3: which thing stands left, middle, right most of the time
def slots(mirage):
    X = torch.stack([(L0 * (Q0 == k)[..., None]).sum(2) for k in range(3)], 2); o = place[None].expand(T_, -1, -1); L = X.gather(2, o[..., None].expand(-1, -1, -1, 8)); Q = torch.where(L.abs().sum(3) > 0, o, torch.full_like(o, -1))
    if mirage:      # a place taken for a thing where nothing is: it goes to the first empty one of the three
        for j in range(3):
            m = (Q0[:, :, j] < 0) & on[:, :, j]; e = (L.abs().sum(3) == 0); f = e.float().argmax(2); m = m & e.any(2); t, i = torch.where(m); L[t, i, f[t, i]] = L0[t, i, j]
    return L, Q
for nm, b in (('as she saw it, pushed together', (L0, Q0)), ('each thing keeps its place', slots(True)), ('each thing keeps its place, no mirages', slots(False))):
    Td.bank = lambda _, b=b: b; r, _ = exam(P, 'x', n=192); print(f'--- {nm}   {HEAD}'); [line('   hand: ' + h, exam(None, 'x', n=768, hand=h)[0][0]) for h in ('note', 'names')]; r, _ = exam(P, 'x', n=192); line('   the four births as born', r.mean(0)); print('        eats by birth ' + ' '.join(f'{float(x):.3f}' for x in r[:, 0]) + ' | again ' + ' '.join(f'{float(x):.2f}' for x in r[:, 4]) + ' | left ' + ' '.join(f'{float(x):.2f}' for x in r[:, 5]) + ' | how soon ' + curve(exam.curve) + f' | {time.time() - t0:.0f} s', flush=True)
Td.bank = bank0
