# What the eye has before it squeezes a thing into eight numbers: the 64 numbers of its last inner layer, for every piece of the second diary; and the same from an eye that was never taught (same make, numbers by lot).
import sys, time, numpy as np, torch; sys.modules.pop('body', None); import body; t0 = time.time(); F_ = body.HERE + 'diary_pieces_body_g5_29.npz'; d = np.load(F_); P = d['piece']; T, N = P.shape[:2]; x = torch.from_numpy(P.reshape(-1, 24, 24, 3)); out = {}
sd = torch.load(body.Ey.HERE + 'eye_2.pt', weights_only=True, map_location='cpu')
for name, lot in (('eye', False), ('lot', True)):
    torch.manual_seed(5); e = body.Eyes(1, sd); fresh = body.Eyes(1, sd)
    if lot: [m.reset_parameters() for m in e.see if hasattr(m, 'reset_parameters')]
    e.eval(); f, z = [], []
    for i in range(0, len(x), 2048): y = ((x[i:i + 2048].float() / 255 - .45) * 3).permute(0, 3, 1, 2); h = e.see[:-1](y); f.append(h.flatten(1)); z.append(e.see[-1](h).flatten(1))
    out[name + '64'] = torch.cat(f).numpy().reshape(T, N, 3, 64); out[name + '8raw'] = torch.cat(z).numpy().reshape(T, N, 3, 8)
np.savez_compressed(body.HERE + 'diary_feat_29.npz', **{k: v.astype(np.float16) for k, v in out.items()}); print({k: (v.shape, float(np.abs(v).mean())) for k, v in out.items()}, f'{time.time() - t0:.0f} s')
