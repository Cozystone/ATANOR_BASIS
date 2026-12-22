"""Live viewer: the present being and the artificial infant, living now, in real time, on the processor. http://localhost:8781
Dog: cross37 X0 core + colour record (E28 grown strengths) in the physical room; one beat = 0.1 s; the food role moves now and then, it is not told.
Infant: newborn (random connections) beside the newest checkpoint of the rearing now running; hidden forms; the checkpoint is read again at every new life."""
import cpu, os, sys, json, time, threading, io, base64, urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); import infant2 as I; sys.path.pop(0); sys.modules.pop('nursery')   # another nursery.py lives in gen1
from grow41 import *
import mujoco
from PIL import Image
V = Path(__file__).parent; DOG = {}; INF = {}; NAME = os.environ.get('INFANT', 'infv3')
def jpg(a, q=82): b = io.BytesIO(); Image.fromarray(a).save(b, 'JPEG', quality=q); return base64.b64encode(b.getvalue()).decode()
def dog():
    th = np.array(json.loads((OUT / 'X0.json').read_text())['theta']); c0 = model('X0'); cam = mujoco.MjvCamera(); cam.lookat[:] = (3.5, 3.3, .2); cam.distance = 9.6; cam.elevation = -52; cam.azimuth = 90; R = None; life = 0; ends = []; seed0 = int(time.time()) % 1000000
    with torch.no_grad():
        while True:
            life += 1; w = room(1, 64000000 + seed0 + life, 'color'); rng = np.random.default_rng(life); c = being(c0, 1, th); m = w.m; nm = lambda t, k: mujoco.mj_name2id(m, t, k)
            m.vis.headlight.ambient[:] = .55; m.vis.headlight.diffuse[:] = .75; m.geom_rgba[nm(mujoco.mjtObj.mjOBJ_GEOM, 'floor'), :3] = (.62, .66, .58)
            for k in ('ws', 'wn', 'ww', 'we'): m.geom_rgba[nm(mujoco.mjtObj.mjOBJ_GEOM, k), 3] = .18
            for j in range(3): m.geom_rgba[int(np.nonzero(m.geom_bodyid == nm(mujoco.mjtObj.mjOBJ_BODY, f'box{j}'))[0][0]), :3] = w.col[0, j].cpu().numpy()
            if R is not None: R.close()
            R = mujoco.Renderer(m, 480, 640); ev = []; meals = 0; nxt = int(rng.integers(150, 230)); died = False
            for t in range(600):
                t0 = time.time()
                if t == nxt: shift(w, torch.ones(1, dtype=torch.bool), rng); ev.append([t, 'switch']); nxt += int(rng.integers(150, 230))
                pic = w.picture(); a = c.act(M.sense9(pic, c.r, w.store, c.last, w.body())); al = w.alive.clone(); role = w.role[0].tolist(); R.update_scene(w.d[0], cam); q = w.q[0]
                DOG.update(scene=jpg(R.render()), eye=jpg((pic[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8).repeat(5, 0).repeat(5, 1), 90), x=float(q[0]), y=float(q[1]), yaw=float(q[2]), gaze=float(q[2] + q[3]), store=float(w.store[0]), box=w.boxn[0].tolist(), role=role, col=w.col[0].tolist(), act=int(a[0]), t=t, life=life, ev=ev[-8:], meals=meals, ends=ends[-12:], dark=t < w.dark)
                dr, hit, dd = w.step(a); c.feel(a, al, dr, hit >= 0)
                if int(hit[0]) >= 0: k = ('food', 'nothing', 'harm')[role[int(hit[0])]]; ev.append([t, k]); meals += k == 'food'
                if bool(dd[0]): died = True; ev.append([t, 'died']); DOG.update(store=0., ev=ev[-8:]); break
                time.sleep(max(0., .1 - (time.time() - t0)))
            ends.append(dict(t=t + 1, died=died, meals=meals)); DOG['ends'] = ends[-12:]; w.pool.shutdown(); time.sleep(2)
class Kid:
    def __init__(s, k, kinds): s.k, s.kinds, s.n = k, kinds, 0; s.new()
    def new(s):
        s.n += 1; s.ok = True; torch.manual_seed(1); s.net = I.Infant().eval()
        if s.kinds:
            try: s.net.load_state_dict(torch.load(I.OUT / f'{NAME}_{s.kinds}_1.pt'))
            except Exception: s.ok = False
        s.g = I.torch.Generator().manual_seed(990000 + s.n); s.w = I.WORLDS[s.k](1, s.g, True); s.h = torch.zeros(1, 1, s.net.hid); s.felt = torch.zeros(1, I.D + 2 * I.A + 1); s.hist = []; s.t = 0
    @torch.no_grad()
    def beat(s):
        if s.t >= I.L + 4 or (s.hist and not s.hist[-1]['al'] and s.t > s.dead + 4): s.new()
        s.t += 1
        if s.t > I.L or (s.hist and not s.hist[-1]['al']): return
        w = s.w; w.sense(); ob = (w.look, torch.stack([w.store, w.lamp], 1), s.felt, w.sound); al = w.alive.float(); s.h, lg, _, _ = s.net(*[x[None] for x in ob], s.h); a = lg[0].argmax(1); s0 = float(w.store[0])
        d = dict(c=((torch.stack([w.look[0, :, 0], w.look[0, :, 4], (w.look[0, :, 1] + w.look[0, :, 5]) * .7], 1) * 1.1 + .5).clamp(.05, .95) * 255).int().tolist(), x=(w.look[0].abs().sum(1) == 0).tolist(), b=int(w.best[0]), v=bool(w.sound.abs().sum() > 0), l=bool(w.lamp[0]), free=bool(getattr(w, 'free', torch.zeros(1))[0]))
        rw, e, ok, pr, _ = w.step(a); d.update(a=int(a[0]), e=int(e[0]), ok=bool(ok[0]), p=bool(pr[0]), d=float(w.store[0]) - s0, s=float(w.store[0]), al=bool(w.alive[0])); s.hist.append(d); s.dead = s.t
        s.felt = torch.cat([I.F.pad(ob[0], (0, 0, 0, 1))[[0], e], s.net.eye[e], s.net.eye[a], rw[:, None] * 10], 1) * al[:, None]
def infant():
    kids = {(k, arm): Kid(k, kinds) for k in 'ABCDGH' for arm, kinds in (('new', ''), ('alone', k), ('mixed', 'ABCDGH'))}
    while True:
        t0 = time.time()
        for (k, arm), z in kids.items(): z.beat(); INF[k + arm] = dict(ok=z.ok, n=z.n, hist=list(z.hist))
        time.sleep(max(0., .4 - (time.time() - t0)))
def curve(k, kinds):
    try: return [dict(m=round(e['u'] * 8184 / 1e6, 2), me=e['hidden'][k], wiped=e['hidden_wiped'][k], alive=e['hidden_alive'][k], silent=e['hidden_silent']['H'], swapped=e['hidden_swapped']['H']) for e in json.loads((I.OUT / f'{NAME}_{kinds}_1.json').read_text())]
    except (OSError, ValueError): return []
class H(SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(V / 'web'), **k)
    def log_message(s, *a): pass
    def do_GET(s):
        u = urllib.parse.urlparse(s.path); q = dict(urllib.parse.parse_qsl(u.query)); k = q.get('k', 'A'); k = k if k in 'ABCDGH' and len(k) == 1 else 'A'
        if u.path == '/dog': o = dict(DOG)
        elif u.path == '/infant': o = {arm: INF.get(k + arm) for arm in ('new', 'alone', 'mixed')}
        elif u.path == '/curve': o = dict(alone=curve(k, k), mixed=curve(k, 'ABCDGH'))
        else: return super().do_GET()
        b = json.dumps(o).encode(); s.send_response(200); s.send_header('Content-Type', 'application/json'); s.send_header('Cache-Control', 'no-store'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
if __name__ == '__main__':
    for f in (dog, infant): threading.Thread(target=f, daemon=True).start()
    print('http://localhost:8781', flush=True); ThreadingHTTPServer(('127.0.0.1', 8781), H).serve_forever()
