# A film of one life at the table where things stay, drawn from the very numbers it lived (nothing is acted): left the table from beside, right what its eye was given, with the places where IT expects a thing (it was never told); the one it wished for is framed in yellow.  Under it how full it is.  What is heard is the very recording that came in at that look; a white ring: somebody calls for the one thing that feeds now.
# OUT, GROWN, WHO, BIRTH, DICE, LOOKS, TRUE may be set before.  08:02: the form of c8_join: a call goes to the ear only, the ear's sheet pulls the hand times trust, the eye taught at other tables; the caller names what feeds TRUE of the time, else one of the other two, and calls also when nothing has turned.  Under the fullness her trust in the caller (white line: nought).  From look LIES on he never tells the truth again (08:40).  Body 32 minutes old; dice fixed before anything was seen (3), nothing picked out.
import gc, importlib.util as U_
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close()
        except BaseException: pass
x_ = None; gc.collect(); S0 = 'WORK/'
def bring(name, path): q_ = U_.spec_from_file_location(name, path); m_ = U_.module_from_spec(q_); q_.loader.exec_module(m_); return m_
Sh, Tr = bring('maker_sheet', S0 + 'maker/ear/sheet.py'), bring('maker_trust', S0 + 'maker/ear/trust.py')
import sys, os, time, subprocess, numpy as np, torch, cv2, mujoco, soundfile
import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body; A = body.A; HERE = body.HERE
G_ = globals(); TRUE, LIES, EYE, OUT, GROWN, WHO, BIRTH, DICE, LOOKS = (G_.get(k, d) for k, d in (('TRUE', 1.), ('LIES', 36), ('EYE', 'tables, same = same thread'), ('OUT', 'child_at_table_3.mp4'), ('GROWN', 'body_g5.pt'), ('WHO', 0), ('BIRTH', 4286), ('DICE', 3), ('LOOKS', 64)))
B = body.Body(1, DICE, grown=GROWN, who=WHO, cap=1, pairs=1); B.frozen = True; B.mend = B.wear = True; B.eye = body.Eyes(1, torch.load(S0 + 'maker/eye/eyes_turn.pt', weights_only=True, map_location='cpu')[EYE]).eval() if EYE else B.eye; OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']); g = torch.Generator().manual_seed(DICE); log = []
_act = body.act
def act(a, z, arm, goal, out=False): log[-1].update(z=z[0].copy(), arm=int(arm[0]), goal=goal[0].copy()); return _act(a, z, arm, goal, out)
q = np.load(HERE + '../ear/voices_one.npz'); ex = np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']) & q['ok']; Z = q['z']; WORDS = q['names']
ln = np.load(HERE + '../ear/one_ear.npz'); ROWS = [np.where((q['word'] == x) & ex)[0] for x in np.unique(q['word'][ex])]; X1 = q['shape'] - ln['mean']; X1 = 1.4 * X1 / np.linalg.norm(X1, axis=1, keepdims=True)
class T(B.room('9')):
    def start(s): super().start(); s.chat = .2
    def sense(s):
        met = s.met.clone(); super().sense(); now, some = s.lamp > 0, s.sound.abs().sum(1) > 0; food = (s.role == 0).float().argmax(1); s.named = torch.where(s.r(s.n) < (TRUE if s.t < LIES else 0.), food, (food + 1 + s.ri(2, s.n)) % 3); said = torch.where(now, s.named, met).clamp(min=0); wd = s.word[s.i, said]; s.rec = int(ROWS[int(wd[0])][int(s.r(1)[0] * len(ROWS[int(wd[0])]))]) if bool(some[0]) else -1; f = some.float()[:, None]; s.sound = 1.4 * torch.from_numpy(q['z'][[max(0, s.rec)]].astype(np.float32)) * f; s.full = torch.from_numpy(X1[[max(0, s.rec)]].astype(np.float32)) * f
w = T(1, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '#', 1; ev = lambda x: x.view(1, 1, *x.shape[1:]).float(); st, felt = J.fresh(1, 1, opts=OP), torch.zeros(1, 17); body.act = act; S2, TR = Sh.Sheet(1, out=.05), Tr.Trust(1, strength=16.)
for t in range(LOOKS):
    w.sense(); heard = w.rec
    log.append(dict(pic=w.X[0].copy(), lap=w.lap[0], skins=[x.copy() for x in w.skins(0)], box=[tuple(x) for x in body.Fd.box(w.XY[0, :w.nb[0]])], heard=heard, call=float(w.lamp[0]) > 0, store=float(w.store[0]), arm=-1, z=w.z[0].copy(), goal=None, trust=float(TR.ear[0]))); hush = (w.lamp <= 0).float(); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); lg, _, _, st = J.beat(p, ev(lk), ev(sto), ev(torch.zeros(1)), ev(w.sound.float() * hush[:, None]), ev(felt), st, OP, el=torch.full((1, 1), w.took)); a = TR.hand(lg.reshape(1, 4), S2.hear(lk, felt[:, :8] * float(t > 0), w.full, w.lamp.float()), lk.abs().sum(2) > 0, w.lamp.float()); best = int(w.best[0]); r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour.float(), al.float()); TR.learn(e, w.savour.float()); log[-1].update(wish=int(a[0]) if int(a[0]) < w.nb[0] else -1, after=float(w.store[0]), gain=float(w.savour[0]))
body.act = _act; c = {k: float(v.sum()) for k, v in w.count.items()}; print('calls', int(c['asked']), 'right', int(c['right']), 'touched', int(c['touched']), 'of', int(c['reached']), '| names heard', [str(WORDS[q['word'][x['heard']]]) + ('!' if x['call'] else '') for x in log if x['heard'] >= 0], flush=True)
b = B.arms; m = b.m; side = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, .02, .06]; cam.distance, cam.azimuth, cam.elevation = 1.05, 62, -28; fps, every = 25, 20; F_ = HERE + 'frames2/'; os.makedirs(F_, exist_ok=True); [os.remove(F_ + f) for f in os.listdir(F_)]; k = 0; cloth = m.texture('cloth').id
def put(x, rec, wish, belly, mark):
    global k; eye = cv2.resize(rec['pic'], (448, 280), interpolation=cv2.INTER_NEAREST).copy()
    for j, q_ in enumerate(rec['box']): c_ = (255, 210, 60) if j == wish else (235, 235, 235); cv2.rectangle(eye, tuple(int(v * 1.4) for v in q_[:2]), tuple(int(v * 1.4) for v in q_[2:]), c_, 3 if j == wish else 1)
    f = np.full((480, 1104, 3), 24, np.uint8); f[:, :640] = x; f[60:340, 648:1096] = eye; cv2.rectangle(f, (648, 372), (1096, 392), (70, 70, 70), 1); cv2.rectangle(f, (650, 374), (650 + int(444 * belly), 390), (90, 200, 120) if belly > .35 else (220, 120, 70), -1)
    if mark: cv2.circle(f, (672, 440), 13, mark, -1)
    cv2.rectangle(f, (648, 398), (1096, 412), (70, 70, 70), 1); tr = float(np.clip(rec['trust'] / 2, -1, 1)); a_, b_ = sorted((872, 872 + int(222 * tr))); cv2.rectangle(f, (a_, 400), (b_, 410), (110, 150, 235), -1); cv2.line(f, (872, 396), (872, 414), (250, 250, 250), 1)
    if rec['call']: cv2.circle(f, (720, 440), 13, (250, 250, 250), 3)
    if rec['heard'] >= 0: cv2.putText(f, str(WORDS[q['word'][rec['heard']]]), (748, 448), cv2.FONT_HERSHEY_SIMPLEX, .8, (250, 250, 250) if rec['call'] else (160, 160, 160), 2)
    cv2.imwrite(F_ + f'{k:05d}.png', f[..., ::-1]); k += 1
d = mujoco.MjData(m); S = np.load('D:/ATANOR-experiments/fetched/speech_commands_v2/single_words.npz')['sound']; track = []
for rec in log:
    if rec['heard'] >= 0: track.append((k / fps, rec['heard']))
    b.lay(rec['lap']); b.picture(None, rec['skins'], rec['z'])
    for i in (*b.tex, cloth): side._gl_context.make_current(); mujoco.mjr_uploadTexture(m, side._mjr_context, i)
    mujoco.mj_setState(m, d, rec['z'], A.STATE); mujoco.mj_forward(m, d); go = b.c0.copy()
    if rec['arm'] >= 0: go[b.U[rec['arm']]] = rec['goal']
    side.update_scene(d, cam); still = side.render().copy(); [put(still, rec, -1, rec['store'], None) for _ in range(5)]; [put(still, rec, rec['wish'], rec['store'], None) for _ in range(4)]
    if rec['arm'] < 0: [put(still, rec, -1, rec['store'], None) for _ in range(8)]; continue
    n = A.SUB + A.STAY
    for t in range(2 * n):
        f = min(1, (t + 1) / A.SUB) if t < n else max(0, 1 - (t - n + 1) / A.SUB); d.ctrl[:] = b.c0 + (go - b.c0) * f; mujoco.mj_step(m, d)
        if t % every == 0: side.update_scene(d, cam); done = t > n - 60; put(side.render(), rec, rec['wish'], rec['after'] if done else rec['store'], None if not done else (90, 210, 120) if rec['gain'] > .05 else (225, 80, 70) if rec['gain'] < -.05 else (150, 150, 150))
print('pictures', k, 'seconds', round(k / fps, 1)); side.close(); x = np.zeros(int(16000 * k / fps) + 16000, np.float32)
for t, j in track: q_ = S[j].astype(np.float32) / 32768.; q_ = q_ / max(.05, np.abs(q_).max()) * .8; a = int(t * 16000); x[a:a + len(q_)] += q_[:len(x) - a]
soundfile.write(F_ + 'voice.wav', x[:int(16000 * k / fps)], 16000); import imageio_ffmpeg; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', F_ + '%05d.png', '-i', F_ + 'voice.wav', '-c:a', 'aac', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', HERE + OUT], check=True); [os.remove(F_ + f) for f in os.listdir(F_)]; print('made', HERE + OUT)
