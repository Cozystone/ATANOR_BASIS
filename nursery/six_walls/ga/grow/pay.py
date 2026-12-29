# does every arm of night/grow.py get paid by its OWN room?  (seat ga, 12-30 01:01, CPU, no brain: a hand that always takes the best thing, and one that always takes the worst)
import sys; sys.path[:0] = ['night', 'fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, types; torch.zeros_like
sys.modules["rt"] = types.ModuleType("rt")
import infant2 as I, importlib
for _m in "flock broad rooms4 roomsS roomM roomsQ roomW roomX room8n roomR roomN roomL roomT roomF roomO roomE_field roomE_craft roomE_on".split():
    try: importlib.import_module(_m)
    except Exception as e: print("not loaded", _m, repr(e)[:160])
print("rooms", "".join(sorted(I.WORLDS)))
DEV = I.DEV; S, n = 3, 40; M = 4 * S; N = M * n; K = I.K
def room(k, g, mended):
    w = I.WORLDS[k](N, g, True); w.floor = .2; w.drain = .05
    if hasattr(w, 'know') and w.know.dim() == 2: w.know[:] = 1.
    for q, v in list(w.__dict__.items()):
        if (q != 'i' or not mended) and torch.is_tensor(v) and v.dim() and v.shape[0] == N: v[:] = v[:4 * n].repeat(S, *[1] * (v.dim() - 1)).clone()
    return w
print('device', DEV)
for k in 'CESR9A':
    w = I.WORLDS[k](N, torch.Generator(device=DEV).manual_seed(5), True); ar = torch.arange(N, device=DEV)
    rowlike = [q for q, v in w.__dict__.items() if torch.is_tensor(v) and v.dim() == 1 and v.shape[0] == N and not v.is_floating_point() and v.dtype != torch.bool and bool((v == ar).all())]
    big = [q for q, v in w.__dict__.items() if torch.is_tensor(v) and v.dim() and not v.is_floating_point() and v.dtype != torch.bool and int(v.max()) >= 4 * n]
    other = [q + ':' + type(v).__name__ for q, v in w.__dict__.items() if not torch.is_tensor(v) and not isinstance(v, (int, float, bool, str, torch.Generator))]
    print(k, type(w).__name__, '| row counters', rowlike, '| whole numbers past one arm', big, '| not plain tensors', other)
    for mended in (False, True):
        out = []
        for pick in ('best', 'other'):
            g = torch.Generator(device=DEV).manual_seed(9); w = room(k, g, mended); w.store = torch.full((N,), .5, device=DEV); w.alive = torch.ones(N, dtype=torch.bool, device=DEV); pay, ok = [], []
            for t in range(24):
                w.sense(); inv = w.best if not hasattr(w, 'wire') else None
                a = w.best if pick == 'best' else (w.best + 1) % K
                if inv is None: a = (w.wire == a[:, None]).float().argmax(1)      # the hand knows its own wires
                rw, e, r, pr, _ = w.step(a); pay.append(w.savour.view(S, 4 * n).mean(1)); ok.append(r.view(S, 4 * n).float().mean(1)); w.alive[:] = True
            out.append(pick + ' pay ' + ' '.join('%.3f' % float(x) for x in torch.stack(pay).mean(0)) + ' right ' + ' '.join('%.2f' % float(x) for x in torch.stack(ok).mean(0)))
        print('   ', 'mended' if mended else 'before', '| arms 1 2 3 |', ' | '.join(out))
