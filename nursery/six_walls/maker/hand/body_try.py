"""seat maker, 12-30: does the one body work for a home?  One child (its real brain, not touched), on the processor alone, no card.  Visits the table again and again with one mind; between visits a room of childhood.  Its body is newborn, or one grown in an hour (GROWN=file WHO=k).  Then: written down, taken up again by another body, the same?
python body_try.py VISITS SEED"""
import sys, types, os, time; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; rt = types.ModuleType('rt'); rt.__file__ = 'rt.py'; none = lambda *a, **k: None; [setattr(rt, x, none) for x in ('build', 'run', 'launch', 'call', 'go')]; sys.modules['rt'] = rt
ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE]; sys.argv = ['x', '-']
import torch, numpy as np, traceback, importlib, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, room8n, roomR, roomN, roomL, roomT, roomF, roomO; torch.set_num_threads(3); torch.set_grad_enabled(False)
def go():
    import body; importlib.reload(body); HAND = body
    t = time.time(); n = int(os.environ.get('N', 1)); SEED = int(ARG[1]); G = os.environ.get('GROWN'); B = body.Body(n, SEED, grown=G, who=int(os.environ.get('WHO', 0)) if G else None); print(f'body made in {time.time() - t:.1f} s; numbers in its nets a life:', sum(p.numel() for m in (B.cf, B.ch, B.eye) for p in m.parameters()) // n, flush=True)
    I.WORLDS['#'] = B.room('9'); OP = 1901858568; p = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); g = torch.Generator().manual_seed(SEED); st, felt, store = J.fresh(1, n, opts=OP), torch.zeros(n, 17), torch.full((n,), .6); ev = lambda x: x.view(1, n, *x.shape[1:]).float(); few = []
    for v in range(int(ARG[0])):
        for k in ('#', 'yIL892ADGHKNPRJm'[v % 16]):
            w = I.WORLDS[k](n, g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, store.clone(); t = time.time()
            for q in range(64):
                w.sense(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(n); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); lg, val, _, st = J.beat(p, ev(lk), ev(sto), ev(lamp), ev(snd), ev(felt), st, OP); a = torch.multinomial(lg.reshape(n, 4).softmax(1), 1, generator=g)[:, 0]; r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al.float())
            store = w.store.float()
            if k == '#':
                took = (time.time() - t) / 64 * 1000; t = time.time(); B.learn(); few.append(w.count)
                if (v + 1) % 4 == 0 or v == int(ARG[0]) - 1: print(f"visit {v + 1:3d} ({(v + 1) * 64 * 1.24 / 60:.0f} min at the table) | {body.tale(few, n)} | touches {B.nx.tolist()} ready {B.ready.tolist()} | a look {took:.0f} ms, practising {time.time() - t:.1f} s | belly {float(store.mean()):.2f}", flush=True); few = []
    z = B.keep(True); torch.save(z, HERE + 'body_try.pt'); small = B.keep(); torch.save(small, HERE + 'body_try_small.pt'); print('to keep, MB: nets', round(os.path.getsize(HERE + 'body_try_small.pt') / 1e6, 2), ' with what it practises', round(os.path.getsize(HERE + 'body_try.pt') / 1e6, 2)); old = {k: v.clone() for k, v in B.cf.state_dict().items()}; [v.zero_() for v in B.cf.state_dict().values()]; B.back(z); print('taken up again, the same:', all(torch.equal(old[k], v) for k, v in B.cf.state_dict().items()), B.nx.tolist(), B.ready.tolist())
for _ in range(40):      # once inside the door it stays: when something breaks it waits for the file to be mended and tries again
    try: go(); break
    except Exception: traceback.print_exc(); print('waiting for a mended file', flush=True); was = os.path.getmtime(HERE + 'body.py'); n = 0
    while os.path.getmtime(HERE + 'body.py') == was and n < 600: time.sleep(1); n += 1
    if n >= 600: break
