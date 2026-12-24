"""What is lost in the trough of room J: the act of looking, or the use of what was seen? For each brain: how likely it is to touch while full and not knowing (by lot, as in rearing); how right its first bite is left alone; and when one single touch is forced on it early in life.      python trough.py BRAIN..."""
import os, sys
if __name__ == '__main__': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, flock as F, infant2 as I; dv = dict(device=F.DEV)
def life(p, force, n=600):
    g = torch.Generator(**dv).manual_seed(4); I.Base.floor = .2; W = I.WORLDS['J'](n, g, True); h = torch.zeros(1, n, F.HID['corr'], **dv); felt = torch.zeros(n, I.D + 2 * I.A + 1, **dv); eye = torch.eye(I.A, **dv); i = torch.arange(n, **dv); bite = torch.full((n,), -1, **dv); right = torch.zeros(n, dtype=torch.bool, **dv); pt, m = 0., 0.; knew = torch.zeros(n, dtype=torch.bool, **dv); done = torch.zeros(n, dtype=torch.bool, **dv)
    for t in range(I.L):
        W.sense(); V = lambda x: x.view(1, 1, n, *x.shape[1:]); h, lg, _, _ = F.fwd('corr', p, V(W.look), V(torch.stack([W.store, W.lamp], 1)), V(felt), V(W.sound), h); lg = lg.view(n, I.A); a = lg.argmax(1); hu, k0, best, lk = W.hungry.clone(), W.know.clone(), W.best.clone(), W.look; q = (~hu & ~k0).float(); pt += float((lg.softmax(1)[:, :I.K].sum(1) * q).sum()); m += float(q.sum())
        if force: go = ~hu & ~k0 & (t >= 2) & ~done; a = torch.where(go, torch.zeros_like(a) + torch.randint(I.K, (n,), generator=g, **dv), a); done |= go
        r, e, ok, pr, _ = W.step(a); tch = e < I.K; new = hu & tch & (bite < 0); right[new] = (e == best)[new]; bite[new] = (t - W.on)[new]; knew |= W.know & ~hu
        felt = torch.cat([torch.nn.functional.pad(lk, (0, 0, 0, 1))[i, e], eye[e], eye[a], r[:, None] * 10], 1) * W.alive.float()[:, None]
    b = (bite >= 0) & (bite < 4); return pt / m, float((right & b).float().mean()), float((right & b & knew).sum() / knew.sum().clamp(min=1)), float(knew.float().mean())
if __name__ == "__main__":
  with torch.no_grad():
      for f in sys.argv[1:]:
          p = {k: v.float()[None] for k, v in torch.load(f, weights_only=True, map_location='cpu').items() if k != 'eye'}; a, b = life(p, False), life(p, True); print(f'{os.path.basename(f)[4:-3]:22s} chance of a touch while full .. {a[0]:.4f} | first bite alone {a[1]:.2f} | after one forced look {b[2]:.2f} (of those who came to know, {b[3]:.2f})', flush=True)
