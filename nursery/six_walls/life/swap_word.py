"""12-30 08:50, seat life ; the lead's question of 08:43: living well goes with calling the covered food by its right name (r .91 to .94 over twenty brains).  Is it the cause, or does it only come along?
  One thing is exchanged and nothing else: WHICH thing her word names at a look at which the food stands under a glass.  Whether she speaks, her hand, her memory, the dice of her voice are her own.
     own      her word as it is
     right    the name of the food, whatever she wants
     from Y   the name of what brain Y would want: Y sees, hears and feels everything this body does, with a memory of its own that has lived through all of it, and has no hand
     itself   from Y = the same brain: must be as `own`, to the last number (the check of this program)
  08:59, after the first table (the name alone gives back a tenth of what the day gave): the hand too, at the same looks
     hand=Y   where her hand leans to at a covered look is what Y leans to ; her word stays her own            both=Y   hand and word
  09:25, the lead's doubt (the hand alone harms: because the wish is one, or only because hand and mouth name different things?)      true=Y   the hand is Y's, the word is always the right name
python swap_word.py LIVES LOOKS SEED THREADS ROW ..      ROW: LETTER:BODY:own | :right | :itself | :BRAIN | :hand=BRAIN | :both=BRAIN | :true=BRAIN      a brain: homen 4283 .. (birth), day1/d8.pt#8@4284n ; newborn memory for all ; from nursery, on the processor"""
import os, sys, time, types; N, LOOKS, SEED, TH, ROWS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), [x.split(':', 2) for x in sys.argv[5:]]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('LOAD', 'SHARE=.25 LONG=60 SHUT=0 ONCE=1 BUSY=4')
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(TH); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0 = 1901858568, I.K, time.time(); HL.Load.RAW = True; KEPT = {}
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.rstrip('n').split('#'); r, of = r.split('@'); q = torch.load(HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain('homen' if of == '4286' else of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
Y_ = [y.split('=')[-1] for _, _, y in ROWS]; M, T = len(ROWS), len(ROWS) * N; body = {k: torch.cat([brain(b)[k] for _, b, _ in ROWS]) for k in brain('homen')}; other = {k: torch.cat([brain(b if y in ('own', 'right', 'itself') else y)[k] for (_, b, _), y in zip(ROWS, Y_)]) for k in body}
way = torch.tensor([0 if y == 'own' or y[:5] == 'hand=' else 1 if y == 'right' or y[:5] == 'true=' else 2 for _, _, y in ROWS]).repeat_interleave(N); hand = torch.tensor([y[:5] in ('hand=', 'both=', 'true=') for _, _, y in ROWS]).repeat_interleave(N); me = OC.Being(J, OP, body, M, N, 'cpu', SEED); ear = me.ear = Em.Ear(T, 'cpu', raw=True, lamp='hers'); shade = types.SimpleNamespace(st=J.fresh(M, N, opts=OP), lg=None, own=None)
cov, guide, ws = torch.zeros(T, dtype=torch.bool), torch.zeros(T, 4), []
def beat(p, *a, **k):
    out = J.beat(p, *a, **k); shade.own = out[0].reshape(T, -1).float(); lg, _, _, shade.st = J.beat(other, *a[:5], shade.st, *a[6:], **k); shade.lg = lg.reshape(T, -1).float()
    for ix, w in ws: cov[ix] = w.under.gather(1, w.role.argmin(1)[:, None])[:, 0]
    shade.used = torch.where((cov & hand)[:, None], shade.lg, shade.own); return (shade.used.reshape(out[0].shape).to(out[0].dtype), *out[1:])      # what the hand will lean to (what the ear adds comes on top of it)
me.J = types.SimpleNamespace(beat=beat, fresh=J.fresh, felt_of=J.felt_of); g = torch.Generator().manual_seed(SEED)
for l in dict.fromkeys(l for l, _, _ in ROWS):
    ix = torch.arange(T)[torch.tensor([r[0] == l for r in ROWS]).repeat_interleave(N)]; w = I.WORLDS[l](len(ix), g, False); w.floor, w.harm, w.room, w.wide = .2, 1., l, 1; ws.append((ix, w))
def voice(z):      # the one thing that is exchanged: which of the three the word is read from, at a covered look
    for ix, w in ws: fd = w.role.argmin(1); cov[ix] = w.under.gather(1, fd[:, None])[:, 0]; guide[ix] = 50. * torch.nn.functional.one_hot((w.o == fd[:, None]).float().argmax(1), 4).float()
    keep = ear.lg; by_y = shade.lg + (keep - shade.used); mine = torch.where((cov & hand)[:, None], shade.own + (keep - shade.used), keep); ear.lg = torch.where((cov & (way == 1))[:, None], guide, torch.where((cov & (way == 2))[:, None], by_y, mine)); y = Em.Ear.voice(ear, z); ear.lg = keep; return y
ear.voice = voice; W, C = torch.zeros(3, T), torch.zeros(4, T)
for t in range(LOOKS):
    pre = [(w.role.argmin(1), w.under.gather(1, w.role.argmin(1)[:, None])[:, 0]) for _, w in ws]; L = me.look(ws)
    for (ix, w), (fd, c0) in zip(ws, pre):
        W[t * 3 // LOOKS, ix] += I.whole(w.store).float() / (LOOKS / 3)
        if t >= LOOKS // 3: s = c0 & (L.say[ix] > 0); C[0, ix] += 1; C[1, ix] += c0.float(); C[2, ix] += s.float(); C[3, ix] += (s & w.und & (w.named == fd)).float()
by = lambda x: x.view(M, N); m = by(W[1:].mean(0)); c = C.view(4, M, N).sum(2)
print(f"{time.strftime('%F %T')} | {N} lives a row, {LOOKS} looks, newborn memory | {os.environ['LOAD']} | dice {SEED} | {time.time() - t0:.0f} s"); print(f"{'home, body':28s} {'exchanged at a covered look':32s} | wholeness by thirds | from a third on (+-) | food covered | says something then, and it is the food")
for r in range(M): print(f"{ROWS[r][0]} {ROWS[r][1]:26s} {ROWS[r][2]:32s} | {' '.join('%.2f' % float(by(x)[r].mean()) for x in W)} | {float(m[r].mean()):.4f} (+-{float(m[r].std() / N ** .5):.4f}) | {float(c[1, r] / c[0, r]):.2f} | {float(c[2, r] / c[1, r].clamp(min=1)):.2f} {float(c[3, r] / c[2, r].clamp(min=1)):.2f}", flush=True)
