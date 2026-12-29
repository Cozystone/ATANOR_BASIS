# The eye that was taught at living tables (turn.py, 07:50: same = the same thread through time, nobody told): what does it give the BRAIN and the ear's sheet at the played-back table (diary 29, 160 exam tables, films and words the eye never met)?  Each eye also with its usual look taken away (the mean over the living tables, as an eye adapts to what is always there), for the taught eyes see different things more alike (.70 against .55).
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; import os
F_ = HD_ + 'looks29_by_eye.npz'
if not os.path.exists(F_):
    sd_ = torch.load(S0 + 'maker/eye/eyes_turn.pt', weights_only=True, map_location='cpu'); s_ = open(S0 + 'maker/eye/eye.py', encoding='utf-8').read(); ns_ = {}; exec(compile("import torch, torch.nn as nn; from torch.nn import functional as F\n" + s_[s_.index('class Eye('):].split('\ndef ')[0].split('\nif __name__')[0], 'eye class', 'exec'), ns_); Eye_ = ns_['Eye']; X_ = np.load(HD_ + 'diary_pieces_body_g5_29.npz'); L_ = np.load(HD_ + 'diary_living_body_g5_37.npz'); out_ = {}
    EYES_ = {'films (as it is)': torch.load(S0 + 'maker/eye/eye_2.pt', weights_only=True, map_location='cpu'), **sd_}; pl_ = L_['piece'][::5, ::2]; okl = (np.arange(3)[None, None] < L_['nb'][::5, ::2, None])
    @torch.no_grad()
    def codes_(e, P): x = torch.from_numpy(P.reshape(-1, 24, 24, 3)); return torch.cat([e(((y.float() / 255 - .45) * 3).permute(0, 3, 1, 2)) for y in x.split(2048)]).view(*P.shape[:3], 8).numpy()
    for nm, sd1 in EYES_.items(): e_ = Eye_(); e_.load_state_dict(sd1); e_.eval(); z_ = codes_(e_, X_['piece']); mu = codes_(e_, pl_)[okl].mean(0); out_[nm] = z_; out_[nm + ' @mean'] = mu; print(nm, 'coded', f'mean look has length {np.linalg.norm(mu):.2f}', f'{time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(F_, **out_)
Lk, X_ = np.load(F_), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); ROOM = Play; nm1 = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
print([k for k in Lk.files if '@' not in k])
for nm, c_ in (('films (as it is)', 0), ('tables, same = same thread', 0), ('films (as it is)', 1), ('tables, same = same thread', 1), ('tables, same = same thread, head tilts (30)', 0), ('tables, same = told by the simulator', 0), ('films only, once more (as long)', 0)):
    z_ = Lk[nm] - c_ * Lk[nm + ' @mean']; z_ = nm1(z_) if c_ else z_; Play.TAB = tables(z_.astype(np.float32), X_['near'], X_['nb']); name = nm + (', usual look taken away' if c_ else ''); w_ = Play.TAB; pr = torch.cat([(w_[:, :, a] * w_[:, :, b]).sum(2).flatten() for a, b in ((0, 1), (0, 2), (1, 2))]); print(f'--- {name} | two of one table {float(pr[pr != 0].median()):.2f}')
    say('no ear, her own mind', go(('fixed', 0.), own=True, true_=1., chat_=.2, keep='unheard')); say('trust, 16', go(('learn', 16., 1.2, .1, .25), own=True, true_=1., chat_=.2, keep='unheard')); say('trust, 32', go(('learn', 32., 1.2, .1, .25), own=True, true_=1., chat_=.2, keep='unheard')); say('the brain hears, sheet wholly', go(('fixed', 1000.), true_=1., chat_=.2))
