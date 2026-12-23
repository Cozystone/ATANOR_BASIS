# the first eyed infant's exam with its eye open, shut (grey), and shown another life's table: does the seen carry the answer?
import sys, torch; sys.path[:0] = ['.']; import eyed as Y, flock as N
torch.cuda.set_per_process_memory_fraction(.1); d = torch.load('out/keep/fullloud_91_u240.pt', weights_only=True); p = {k: v[None].to(Y.DEV) for k, v in d.items() if k != 'eye'}; real = Y.draw
for name, f in dict(open=real, shut=lambda *a, **k: real(*a, **k) * 0 + .5, others=lambda *a, **k: real(*a, **k).roll(1, 0)).items():
    Y.draw = f; g = torch.Generator(device=Y.DEV).manual_seed(880001); Z = Y.live('corr', p, [{'H': 1024}], g, hid=True); ok, pr = Z[9], Z[10]; print(name, 'right', round(float((ok * pr).sum() / pr.sum()), 3), 'looked at', N.NEAR, flush=True)
