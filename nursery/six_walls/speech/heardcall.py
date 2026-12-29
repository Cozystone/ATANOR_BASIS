"""Does she come when called, with na's board and with names on it (12-30, speech; na's second question)?   Copies of the home child, her saved memory and belly; processor only.
Two minutes at home (a touch in thirty moves the food, what is touched is named), then a visitor: 24 times, every ten looks, food is moved and its true name called.  Right at once = the very next touch is the thing called.  (seat life's called2.py: the child as it is .88)
  also: made to point (the thing leant to most is the one called), hungry (belly .3 at every call), a false name (the other thing that does not feed is called: does she follow the word or not?), nobody calls (the lamp only)
env as na's boards: FOOD=1 GIFTDIR=pair_name PAIRS=1 SHEETS=16 PATCHES='...'      python heardcall.py COPIES [LOOKS] [SEED]"""
import os, sys, time; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; S = 'WORK/'; N, WARM, SEED = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 120, int(sys.argv[3]) if len(sys.argv) > 3 else 7; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S + 'na_check', S + 'life_home/rooms']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'
if FOOD: import gift
import torch, math, plain_5 as J, infant2 as I, home_room as H; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4))); torch.set_grad_enabled(False); OP = gift.OP if FOOD else 1901858568; Z = torch.load(S + 'maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); t0 = time.time()
if FOOD: P['bank.trust'][:, 0].fill_(math.log(.3))
u = lambda x: x[None].float()
class Lives:
    def __init__(s):
        s.w = w = I.WORLDS['^'](N, torch.Generator().manual_seed(SEED), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(N, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(N, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(N, 1); s.felt = Z['felt'].repeat(N, 1); s.g = torch.Generator().manual_seed(SEED + 1); new = J.fresh(1, N, opts=OP); old = [x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']]; s.st = tuple(torch.cat([o, b[..., o.shape[-1]:]], -1) if o.shape != b.shape and o.shape[:-1] == b.shape[:-1] else (o if o.shape == b.shape else b) for o, b in zip(old + list(new[len(old):]), new))      # na's board starts empty beside her own memory
    def twin(s): t = object.__new__(Lives); w = object.__new__(type(s.w)); w.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in s.w.__dict__.items()}); w.g = torch.Generator(); w.g.set_state(s.w.g.get_state()); t.w, t.st, t.felt, t.g = w, tuple(x.clone() for x in s.st), s.felt.clone(), torch.Generator().manual_seed(SEED + 9); return t
    def look(s, firm): w = s.w; w.sense(); lk = w.look.clone(); lg, _, _, s.st = J.beat(P, u(lk), u(w.store), u(w.lamp.float()), u(w.sound.float()), u(s.felt), s.st, OP); lg = lg.reshape(N, 4); s.top = w.o.gather(1, lg[:, :3].argmax(1)[:, None])[:, 0]; a = lg.argmax(1) if firm else torch.multinomial(lg.softmax(1), 1, generator=s.g)[:, 0]; r, e, *_ = w.step(a); s.felt = J.felt_of(lk, e, a, w.savour, torch.ones(N))
    def visit(s, belly=0, say='true', calls=24):
        g = torch.Generator().manual_seed(77); R = []
        for c in range(calls):
            w = s.w; d = 1 + torch.randint(0, 2, (N,), generator=g); old = w.role.argmin(1); new = (old + d) % 3; oth = (old + 3 - d) % 3; w.do('feed', new); said = new if say == 'true' else oth
            if say != 'nobody': w.do('call', said)
            w.store = torch.full_like(w.store, belly) if belly else w.store; s.look(True); R.append(torch.stack([(w.met == said).float(), (w.met < 0).float(), (s.top == said).float(), (w.met == new).float()])); [s.look(True) for _ in range(9)]
        R = torch.stack(R); return ' '.join(f'{x:.2f}' for x in [R[0, 0].mean(), R[1:, 0].mean(), R[1:, 1].mean(), R[1:, 2].mean(), R[1:, 3].mean()])
l = Lives(); b = f_ = 0.
for t in range(WARM): f = l.w.role.argmin(1); l.look(False); b += float(I.whole(l.w.store).mean()) / WARM; f_ += float((l.w.met == f).float().mean()) / WARM
print('board', os.environ.get('GIFTDIR', 'none (as it is)'), os.environ.get('PATCHES', ''), '| copies', N, '| at home first', WARM, f'belly {b:.3f} on food {f_:.2f}', flush=True); print('                          first call, later, rests, made to point at the called, went to what feeds')
for k, a in dict(called_truly=dict(), called_truly_hungry=dict(belly=.3), called_falsely=dict(say='false'), nobody_calls=dict(say='nobody')).items(): print(f'   {k:22s}', l.twin().visit(**a), f'({time.time() - t0:.0f} s)', flush=True)
