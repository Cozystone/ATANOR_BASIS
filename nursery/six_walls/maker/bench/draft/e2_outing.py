# Does the table, put together as one outing with its own ear (hand/outing.py), work when the child's own look (life_home/one_child.py, seat life's, with one line more) lives at it?  24 copies of four births.  Two visits all together; then half of them at the table while the others stand in the room of codes; then everything written down, one more visit, taken back and lived again: the same to the last number?
import torch; torch.set_num_threads(3)
import sys, os, time, gc, copy, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); S0 = 'WORK/'; import plain_5 as J, infant2 as I; [sys.modules.pop(k, None) for k in ('body', 'outing')]; sys.path.append(S0 + 'maker/hand')
if not os.path.exists(S0 + 'maker/eye/eye_3.pt'): torch.save(torch.load(S0 + 'maker/eye/eyes_turn.pt', weights_only=True, map_location='cpu')['tables, same = same thread'], S0 + 'maker/eye/eye_3.pt'); print('eye_3.pt written')
import body, outing, types; src = open(S0 + 'life_home/one_child.py', encoding='utf-8').read(); a = "        L.lp = L.lg.log_softmax(1);"; assert src.count(a) == 1; src = src if "'pull'" in src else src.replace(a, "        for ix, w in rooms: hasattr(w, 'pull') and L.lg.__setitem__(ix, w.pull(L.lg[ix], s.felt[ix], None if s.deaf is None else s.deaf[ix]))\n" + a); OC = types.ModuleType('one_child_with_table'); exec(compile(src, 'one_child_with_table', 'exec'), OC.__dict__)
M, n = 4, 6; N = M * n; OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in (4283, 4284, 4285, 4286)]); B = body.Body(N, 3, grown='body_g5.pt', who=[i % 4 for i in range(N)], cap=1, pairs=1); B.frozen = True; outing.new_eye(B); E = outing.Ears(N); Table = outing.outing(B, E); she = OC.Being(J, OP, p, M, n, seed=5); g = torch.Generator().manual_seed(5); t0 = time.time(); allof = torch.arange(N)
def visit(rooms, what):
    for ix, w in rooms: w.floor, w.harm, w.room, w.wide = .2, 1., '#', 1
    el = torch.ones(N); [el.__setitem__(ix, 1.24) for ix, w in rooms if hasattr(w, 'pull')]; T_ = [w for _, w in rooms if hasattr(w, 'pull')][0]; ixT = [ix for ix, w in rooms if hasattr(w, 'pull')][0]; right = asked = wrote = 0; tr = []
    for t in range(64):
        L = she.look(rooms, polite=True, el=el); c = T_.called > 0; food = (T_.role == 0); asked += int(c.sum()); tr.append(L.lg.clone()); assert float(L.lamp[ixT].abs().sum()) == 0 and float((L.heard[ixT] * T_.called[:, None]).abs().sum()) == 0, 'a told word reached her brain'
        right += int((c & (L.sav[ixT] > 0)).sum())
    print(f'{what:44s} | calls {asked}, fed at a call {right / max(1, asked):.2f} | trust {E.T.ear.mean():.2f} | names laid {float((E.S.Q.abs().sum((1, 2)) > 0).float().mean()):.2f} of copies | {body.tale([T_.count], len(ixT))[:230]} | {time.time() - t0:.0f} s', flush=True); return torch.stack(tr)
w = Table(N, g, True); w.bodies(allof); visit([(allof, w)], 'all at the table'); w = Table(N, g, True); w.bodies(allof); visit([(allof, w)], 'all at the table, second table')
half, rest = allof[::2], allof[1::2]; q0 = E.S.Q[rest].clone(); w = Table(len(half), g, True); w.bodies(half); o = I.WORLDS['9'](len(rest), g, True); visit([(half, w), (rest, o)], 'half at the table, half in the room of codes'); print('the ears of those who were not there are as they were:', bool((q0 == E.S.Q[rest]).all()))
kept = copy.deepcopy(dict(she=she.keep(), ears=E.keep(), g=g.get_state(), dice=B.r.bit_generator.state, lie=[copy.deepcopy(getattr(B, k)) for k in ('off', 'weary', 'worn', 'vain', 'lie', 'at_table', 'kn', 'cl', 'visits', 'clock', 'nt', 'nh')]))
w = Table(N, g, True); w.bodies(allof); one = visit([(allof, w)], 'one more visit'); she.back(kept['she']); E.back(kept['ears']); g.set_state(kept['g']); B.r.bit_generator.state = kept['dice']; [setattr(B, k, copy.deepcopy(v)) for k, v in zip(('off', 'weary', 'worn', 'vain', 'lie', 'at_table', 'kn', 'cl', 'visits', 'clock', 'nt', 'nh'), kept['lie'])]; w = Table(N, g, True); w.bodies(allof); two = visit([(allof, w)], 'taken back, the same visit again'); print('the same to the last number:', bool((one == two).all()), f'(largest difference {float((one - two).abs().max()):.2g})')
