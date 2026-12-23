"""Live PC viewer of the small physical table: the company arm, moving in real seconds, and what its eye gets. http://localhost:8782
Two infants side by side, a newborn and the grown one: each life is lived in its own brain and the same physics as in rearing, then played in real seconds (kid()). Other modes: a test motion written by hand, or whoever drags the two sliders; the page says which."""
import os
os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', LOUD='.28', GAIN='1', FORE='1', FIRM='4.3', GLANCES='4', OMP_NUM_THREADS='2')
import sys, json, time, threading, io, base64, urllib.parse, pathlib
sys.path[:0] = ['D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/body', 'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge']
import numpy as np, mujoco, torch, table as T
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from PIL import Image
from eye_gpu import RetinaGPU
torch.set_num_threads(1); WEB = pathlib.Path(__file__).parent / 'armweb'; S, C, LOCK = {}, dict(mode='kids', yaw=0., pitch=-1.8, az=60., el=-28., dist=.85, new=False, seen=0.), threading.Lock()
jpg = lambda a, q=85: (lambda b: (Image.fromarray(a).save(b, 'JPEG', quality=q), base64.b64encode(b.getvalue()).decode())[1])(io.BytesIO())
def world():
    seed = 0
    while True:
        m, d = T.table(seed=seed); big, small = mujoco.Renderer(m, 640, 960), mujoco.Renderer(m, 160, 480); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, -.2, .08]; up = mujoco.MjvCamera(); up.lookat[:] = [0, -.2, 0]; up.distance, up.azimuth, up.elevation = .72, 90, -80; eye = RetinaGPU(1, 40, 120, device='cpu', newborn=True, fov_deg=(62., 22.)); every = torch.ones(1, dtype=torch.bool)
        clock, plan, last, trail, sheets, t0, n, count = 0., [], -1, [], None, time.time(), 0, [0, 0, 0]
        while not C['new']:
            if time.time() - C['seen'] > 5 or C['mode'] == 'kids': time.sleep(.1); t0 = time.time() - d.time; continue      # nobody is looking: rest
            if C['mode'] == 'hand': goal = np.array([C['yaw'], C['pitch']]); plan = []
            else:
                if not plan:
                    i = int(np.random.randint(3)); x = d.body(f'thing{i}').xpos; y = float(np.arctan2(x[0], -(x[1] + .0452))); plan = [[y, -1.8, 1.], [y, -1.2, .9], [y, -1.8, .7]]
                goal = np.array(plan[0][:2]); plan[0][2] -= .04
                if plan[0][2] <= 0: plan.pop(0)
            hit = -1
            for _ in range(10):
                d.ctrl[:] += np.clip(goal - d.ctrl, -.012, .012); mujoco.mj_step(m, d); hit = max(hit, T.touched(m, d))
            if hit >= 0 and hit != last: count[hit] += 1
            last = hit; cam.azimuth, cam.elevation, cam.distance = C['az'], C['el'], C['dist']; big.update_scene(d, cam); scene = big.render().copy(); small.update_scene(d, 'head'); head = small.render().copy(); big.update_scene(d, up); top = big.render()
            if n % 8 == 0:      # a glance about every third of a second, newborn reflexes only: nothing has been learnt
                rgb = torch.from_numpy(np.asarray(Image.fromarray(head).resize((120, 40), Image.BOX)).copy()).float()[None]; clock += .7
                if n: eye.choose(eye.topheavy(rgb) * eye.nb['top_w'], t=clock, which=every)
                g = eye.look(rgb, t=clock)[0]; trail = (trail + [[float(eye.cx[0]), float(eye.cy[0])]])[-5:]; q = g.view(27, 16, 16)[:15].reshape(5, 3, 16, 16).clamp(0, 1).permute(0, 2, 3, 1).numpy(); sheets = jpg(np.asarray(Image.fromarray((np.hstack(q) * 255).astype(np.uint8)).resize((800, 160), 0)), 90)
            with LOCK: S.update(scene=jpg(scene), eye=jpg(head), top=jpg(top), sheets=sheets, gaze=trail, yaw=float(d.joint('Rotation').qpos[0]), pitch=float(d.joint('Pitch').qpos[0]), touch=hit, count=count, t=d.time, mode=C['mode'], table=seed + 1)
            n += 1; lag = t0 + d.time - time.time()
            if lag > 0: time.sleep(lag)
            elif lag < -.5: t0 = time.time() - d.time
        C['new'] = False; seed += 1; big.close(); small.close()
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; KIDS = dict(new={}, grown={}); GO = threading.Lock()
def brain(who):
    import glob; f = sorted(glob.glob(NUR + '/out/arm*_*.pt'), key=os.path.getmtime)
    if who == 'grown': return (f[-1], os.path.getmtime(f[-1])) if f else (None, 0)
    return ('', 0)
def kid(who):
    os.chdir(NUR); sys.path[:0] = [NUR, NUR + '/body']
    with GO: import armed as A
    m, d = T.table(); R = mujoco.Renderer(m, 480, 720); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, -.2, .08]; seed = 7000; past = []; had = p = None; G = [m.geom(f'thing{i}').id for i in range(3)]
    while True:
        if time.time() - C['seen'] > 5 or C['mode'] != 'kids': time.sleep(.2); continue
        f, at = brain(who)
        if f is None:
            with LOCK: KIDS[who] = dict(none=True)
            time.sleep(1); continue
        if (f, at) != had:
            try: q = torch.load(f, weights_only=True, map_location='cpu') if f else A.born('corr', 91).state_dict()
            except Exception: time.sleep(1); continue      # being written just now
            p = {k: v[None].float() for k, v in q.items() if k != 'eye'}; had, past = (f, at), []
            if (p['eyeA_mid'] == 0).all():      # a newborn's nerves grow used to what is there in its first moment, measured over many lives as in rearing
                with GO: A.L, keep_ = 1, A.L; A.live('corr', p, 32, torch.Generator().manual_seed(1), 6999, act=True); A.L = keep_
            j = f.rsplit('_', 1)[0] + '.json' if f else ''; lived = (json.load(open(j))[-1]['u'] * 1024 if j and os.path.exists(j) else 0)
        with GO: film = []; nm = os.path.basename(brain('grown')[0] or ''); A.MOVE = nm.startswith('armmov'); A.WORTH = [.02, .25, .06] if nm.startswith('armmovable') else [.03, .15, .1]; A.live('corr', p, 1, torch.Generator().manual_seed(seed), seed, act=True, film=film)      # acts as it does while being reared: by its own leanings, not always the strongest
        seed += 1; ate = bad = 0; t0 = time.time(); col = torch.sigmoid(film[0]['look'] * 2.6)[:, :3].numpy() * .88 + .12; m.geom_rgba[G, :3] = col
        for b, q in enumerate(film):
            if C['mode'] != 'kids': break
            mujoco.mj_setState(m, d, q['z'], mujoco.mjtState.mjSTATE_FULLPHYSICS); mujoco.mj_forward(m, d); eye = jpg(q['rgb'].clamp(0, 255).byte().numpy()); shown = False
            for k in range(50):
                d.ctrl[:] = q['g0'] + (q['g1'] - q['g0']) * min(1, (k + 1) / 35); mujoco.mj_step(m, d)
                if k % 13 == 12:
                    if q['hit'] >= 0 and k > 24 and not shown: shown = True; ate += q['hit'] == q['food']; bad += q['hit'] != q['food']
                    cam.azimuth, cam.elevation, cam.distance = C['az'], C['el'], C['dist']; R.update_scene(d, cam); s = jpg(R.render())
                    with LOCK: KIDS[who] = dict(scene=s, eye=eye, gaze=q['xy'].tolist(), full=q['store'], alive=q['alive'], beat=b + 1, ate=int(ate), bad=int(bad), hit=(('food' if q['hit'] == q['food'] else 'other') if shown else ''), food=q['food'], colors=(col * 255).astype(int).tolist(), lived=lived, past=past[-6:])
                    lag = t0 + b * .2 + (k + 1) * .004 - time.time(); lag > 0 and time.sleep(lag)
            if not q['alive']: time.sleep(1.2); break
        else: b += 1
        past.append([int(ate), int(bad)]); time.sleep(.6)
class H(SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(WEB), **k)
    def log_message(s, *a): pass
    def do_GET(s):
        u = urllib.parse.urlparse(s.path); q = dict(urllib.parse.parse_qsl(u.query))
        if u.path not in ('/frame', '/set'): return super().do_GET()
        C['seen'] = time.time(); lim = dict(yaw=(-1.2, 1.2), pitch=(-2.2, -1.1), az=(-1e4, 1e4), el=(-85., -4.), dist=(.45, 2.))
        for k, (a, b) in lim.items():
            if k in q:
                try: C[k] = min(b, max(a, float(q[k])))
                except ValueError: pass
        if q.get('mode') in ('test', 'hand', 'kids'): C['mode'] = q['mode']
        if q.get('new'): C['new'] = True
        with LOCK: o = json.dumps((dict(mode='kids', kids=KIDS) if C['mode'] == 'kids' else S) if u.path == '/frame' else {}).encode()
        s.send_response(200); s.send_header('Content-Type', 'application/json'); s.send_header('Cache-Control', 'no-store'); s.send_header('Content-Length', str(len(o))); s.end_headers(); s.wfile.write(o)
if __name__ == '__main__':
    [threading.Thread(target=f, args=a, daemon=True).start() for f, a in ((world, ()), (kid, ('new',)), (kid, ('grown',)))]; print('http://localhost:8782', flush=True); ThreadingHTTPServer(('127.0.0.1', 8782), H).serve_forever()
