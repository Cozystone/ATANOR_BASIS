"""lesson_names.py (12-30 10:20, speech): "WHAT WILL IT BE CALLED?"  An evening lesson for her eye, of the same make as the one she has about what a touch will feel like.
She has three eyes, links by which a look becomes the key under which a memory is laid (look.weight, eye2.weight, bank.look).  Going through a visit again she says to herself, at every touch, what the thing will be called, out of what she has heard in this very home so far (a sheet with her own memory's rule and her own keys) ; then the name comes.
The error is laid upon the eyes: they move so that the guess would have been nearer.  Nothing is said about which part of a look matters ; a name heard by lot has no slope but noise ; where no word is said there is no lesson.
lesson(p, X, dt) -> the mean error left, one a brain (backward gives the push on the eyes).   X: brains, looks, lives, 51 (look 24, sound 8, belly, lamp, felt 17) as E.push takes it: at look t the felt part holds the look of what was touched a look ago, the sound is its name."""
import torch
EYES = ('look.weight', 'eye2.weight', 'bank.look'); GB, CB = 16, 12
def keys(p, x):      # brains, looks, lives, 8  ->  a list of (brains, looks, lives, sheets, cells), every key of length one
    out = []
    for k in EYES:
        if k in p: y = torch.tanh(torch.einsum('mtni,moi->mtno', x, p[k])); y = y.view(*y.shape[:3], GB, CB) if k == 'bank.look' else y[:, :, :, None]; out.append(y / ((y ** 2).sum(4, keepdim=True) + 1e-4).sqrt())
    return out
def lesson(p, X, firm=.8, taste=0., name=1.):
    x, on = X[..., 34:42], (X[..., 42:45].sum(-1) > .5).float() * (X[..., 33] < .5).float(); s = X[..., 24:32]; heard = on * (s.abs().sum(-1) > 1e-6).float()
    y = torch.cat([name ** .5 * s, taste ** .5 * X[..., 50:51] / 3 * 1.4], 3); w = torch.where(torch.arange(9, device=X.device) < 8, heard[..., None], on[..., None] * float(taste > 0)); loss = 0.
    for k in keys(p, x):
        M, T, n, G, C = k.shape; S = torch.zeros(M, n, G, 9, C, device=X.device, dtype=X.dtype); e2 = 0.
        for t in range(T):
            kt = k[:, t]; err = (y[:, t, :, None] - torch.einsum('mngqc,mngc->mngq', S, kt)) * w[:, t, :, None]; e2 = e2 + (err ** 2).sum((1, 3)).mean(1); S = S + firm * err[..., None] * kt[..., None, :]
        loss = loss + e2 / w.sum((1, 2, 3)).clamp(min=1.)
    return loss / len(EYES)
