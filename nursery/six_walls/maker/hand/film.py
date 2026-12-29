"""A life of a copy of the child in the two-armed body, drawn in real time from the very numbers it lived (nothing is acted): left the table from beside, right what its eye was given, with the patches it saw; the one it wished for is framed.  Under it how full it is.
What is heard is the very recording that came in through its ear at that look: a real person saying the name of the thing just touched, or (white ring) calling for one.
python film.py BRAIN EYE HAND EAR DICE LOOKS OUT.mp4"""
import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; BR, EYE, HAND, EAR, DICE, LOOKS, OUT = sys.argv[1:]; sys.argv = ['room_body.py', '9', '1', DICE, BR]; sys.path[:0] = [HERE]
import room_body as RB, numpy as np, torch, cv2, mujoco, arms as A, subprocess, soundfile, room_hear as RH, hear as He
Y, I, J = RB.Y, RB.I, RB.J; tape = []; R = RH.said_by_people(RB.bodied('9', EYE, HAND, False), EAR)
class Taped(R):
    def start(s): super().start(); tape.append(s)
    def eff(s, a):
        a_ = int(a[0]); go = a_ < 3 and a_ < s.nb[0]; b = s.B[0].copy(); g, sure = s.hand_().reach(s.B[0:1, min(a_, 2)])[:2]; arm = int(sure[0].argmax()) if go else -1; e = super().eff(a); s.rec = dict(P=s.Q[0].copy(), skin=[RB.FILM[s.f3[0, j], j, s.at[0, j]].copy() for j in range(3)], box=b[:s.nb[0]], wish=a_ if go else -1, arm=arm, goal=np.clip(g[0, max(arm, 0)], A.LO - .5, A.HI + .5), store=float(s.store[0]), call=float(s.lamp[0]) > 0, said=float(s.sound[0].abs().sum()) > 0, e=int(e[0]), best=int(s.best[0]), heard=int(s.heard[0])); return e
    def hand_(s):
        if not hasattr(s, '_h'): s._h = RB.Hd.Hand(); s._h.load_state_dict(torch.load(HERE + HAND, weights_only=True))
        return s._h
    def step(s, a): was = s.store.clone(); out = super().step(a); s.rec['after'] = float(s.store[0]); s.rec['gain'] = float(s.savour[0]); s.log = getattr(s, 'log', []) + [s.rec]; return out
old = I.WORLDS['9']; I.WORLDS['9'] = Taped
with torch.no_grad(): r = Y.lives(RB.p, [('9', 1)], RB.OP, int(DICE), True, floors=(.2,), T=int(LOOKS))
w = tape[0]; b = w.body; print('right', r, 'looks', len(w.log), 'touched', sum(x['e'] < 3 for x in w.log), 'fed', sum(x['gain'] > .05 for x in w.log), 'harmed', sum(x['gain'] < -.05 for x in w.log), 'calls', sum(x['call'] for x in w.log))
m = b.m; side = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, .02, .06]; cam.distance, cam.azimuth, cam.elevation = 1.05, 62, -28; fps = 25; every = 20      # 25 pictures a second of 2 ms steps
os.makedirs(HERE + 'frames', exist_ok=True); [os.remove(HERE + 'frames/' + f) for f in os.listdir(HERE + 'frames')]; k = 0
def put(x, rec, wish, belly, mark):
    global k; eye = cv2.resize(rec['pic'], (448, 280), interpolation=cv2.INTER_NEAREST).copy()
    for j, q in enumerate(rec['box']): c = (255, 210, 60) if j == wish else (235, 235, 235); cv2.rectangle(eye, tuple(int(v * 1.4) for v in q[:2]), tuple(int(v * 1.4) for v in q[2:]), c, 3 if j == wish else 1)
    f = np.full((480, 1104, 3), 24, np.uint8); f[:, :640] = x; f[60:340, 648:1096] = eye; cv2.rectangle(f, (648, 372), (1096, 392), (70, 70, 70), 1); cv2.rectangle(f, (650, 374), (650 + int(444 * belly), 390), (90, 200, 120) if belly > .35 else (220, 120, 70), -1)
    if mark: cv2.circle(f, (672, 430), 13, mark, -1)
    if rec['call']: cv2.circle(f, (720, 430), 13, (250, 250, 250), 3)
    cv2.imwrite(HERE + f'frames/{k:05d}.png', f[..., ::-1]); k += 1
d = mujoco.MjData(m); VOICE = np.load(He.HERE + 'words.npz'); wav, wn = VOICE['wav'], VOICE['n']; track = []
for rec in w.log:
    if rec['heard'] >= 0: track.append((k / fps, rec['heard']))
    rec['pic'] = b.picture(rec['P'], rec['skin'])
    for i in range(3):      # the same skins for the second painter
        side._gl_context.make_current(); mujoco.mjr_uploadTexture(m, side._mjr_context, b.tex[i])
    mujoco.mj_setState(m, d, b.state(rec['P']), A.STATE); mujoco.mj_forward(m, d); go = b.c0.copy()
    if rec['wish'] >= 0: go[b.U[rec['arm']]] = rec['goal']
    side.update_scene(d, cam); still = side.render().copy(); [put(still, rec, -1, rec['store'], None) for _ in range(4)]; [put(still, rec, rec['wish'], rec['store'], None) for _ in range(5)]
    if rec['wish'] < 0: [put(still, rec, -1, rec['store'], None) for _ in range(8)]; continue
    n = A.SUB + A.STAY
    for t in range(n + 200):
        f = min(1, (t + 1) / A.SUB) if t < n else max(0, 1 - (t - n + 1) / 170); d.ctrl[:] = b.c0 + (go - b.c0) * f; mujoco.mj_step(m, d)
        if t % every == 0: side.update_scene(d, cam); done = t > n - 60; put(side.render(), rec, rec['wish'], rec['after'] if done else rec['store'], None if not done else (90, 210, 120) if rec['gain'] > .05 else (225, 80, 70) if rec['gain'] < -.05 else (150, 150, 150))
print('pictures', k, 'seconds', round(k / fps, 1)); side.close(); b.see_.close()
x = np.zeros(int(16000 * k / fps) + 16000, np.float32)
for t, j in track: q = wav[j, :wn[j]].astype(np.float32); q = q / max(1., np.abs(q).max()) * .8; a = int(t * 16000); x[a:a + len(q)] += q[:len(x) - a]
soundfile.write(HERE + 'frames/voice.wav', x[:int(16000 * k / fps)], 16000); print('names heard', len(track))
import imageio_ffmpeg; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', HERE + 'frames/%05d.png', '-i', HERE + 'frames/voice.wav', '-c:a', 'aac', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', HERE + OUT], check=True); [os.remove(HERE + 'frames/' + f) for f in os.listdir(HERE + 'frames')]; print('made', HERE + OUT)
