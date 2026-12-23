"""Live viewer: the present being and the artificial infant, living now, in real time, on the processor. http://localhost:8781
Dog: cross37 X0 core + colour record (E28 grown strengths) in the physical room; one beat = 0.1 s; the food role moves now and then, it is not told.
Infant: newborn (random connections) beside the one of tonight, the one being reared now (found by itself), the one that lived in this room only, and the one that lived longest; hidden forms; read again at every new life. Only what is being looked at lives (the processor is shared with the nursery)."""
import os; os.environ['BARS'] = 'A.61'
import cpu, re, sys, json, time, threading, io, base64, urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); import infant2 as I, flock as FL; sys.path.pop(0); sys.modules.pop('nursery')   # another nursery.py lives in gen1
from grow41 import *
import mujoco
from PIL import Image
V = Path(__file__).parent; DOG = {}; INF = {}; KS = 'NARGDHPKg'; PACE = [.8]; BORN = json.loads((V / 'born.json').read_text()); FIX = dict(tonight=('firm', 'unit', 'ADGHKNPR', 83), long=('mild', 'hebb', 'ADHKNPRV', 3))
OLD = set('noD mix noG noP wide noN noK noR first2 wideb bundle hungry mild then pays all long half open split season even'.split())      # reared with 8192 lives between corrections; all later ones 2048
SEEN = {}; LOOK = re.compile(r'inf(\w+)-(gru|hebb|corr|unit|big)_([A-Za-z]+)_(\d+)\.pt$')
def looked(x, s=10): return time.time() - SEEN.get(x, 0) < s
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
                while not looked('dog'): time.sleep(.3)
                t0 = time.time()
                if t == nxt: shift(w, torch.ones(1, dtype=torch.bool), rng); ev.append([t, 'switch']); nxt += int(rng.integers(150, 230))
                pic = w.picture(); a = c.act(M.sense9(pic, c.r, w.store, c.last, w.body())); al = w.alive.clone(); role = w.role[0].tolist(); R.update_scene(w.d[0], cam); q = w.q[0]
                DOG.update(scene=jpg(R.render()), eye=jpg((pic[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8).repeat(5, 0).repeat(5, 1), 90), x=float(q[0]), y=float(q[1]), yaw=float(q[2]), gaze=float(q[2] + q[3]), store=float(w.store[0]), box=w.boxn[0].tolist(), role=role, col=w.col[0].tolist(), act=int(a[0]), t=t, life=life, ev=ev[-8:], meals=meals, ends=ends[-12:], dark=t < w.dark)
                dr, hit, dd = w.step(a); c.feel(a, al, dr, hit >= 0)
                if int(hit[0]) >= 0: k = ('food', 'nothing', 'harm')[role[int(hit[0])]]; ev.append([t, k]); meals += k == 'food'
                if bool(dd[0]): died = True; ev.append([t, 'died']); DOG.update(store=0., ev=ev[-8:]); break
                time.sleep(max(0., .1 - (time.time() - t0)))
            ends.append(dict(t=t + 1, died=died, meals=meals)); DOG['ends'] = ends[-12:]; w.pool.shutdown(); time.sleep(2)
def lives(tag, rooms, u): return round(u * (8192 if len(rooms) > 1 and tag.split('-')[0] in OLD else 2048) / 1e6, 2)
def newest(k, arm):
    """the file to show: the newest group reared for this room alone, or (now) for six rooms and more; lowest seed of the group. tonight, long: kept brains"""
    if arm in FIX: t, n, r, z = FIX[arm]; f = I.OUT / 'keep' / f'inf{t}-{n}_{r}_{z}.pt'; return (f, n, r, z, t) if f.exists() and k in r else None
    q = [(f.stat().st_mtime, m[1], m[2], m[3], int(m[4]), f) for f in I.OUT.glob('inf*.pt') if (m := LOOK.match(f.name)) and (m[3] == k if arm == 'alone' else len(m[3]) > 5 and k in m[3])]
    if not q: return None
    n = max(q)[1:4]; z = min((x for x in q if x[1:4] == n), key=lambda x: x[4]); return z[5], z[2], z[3], z[4], z[1]
def record(k, arm):
    z = newest(k, arm)
    if not z: return []
    try: return [dict(m=lives(z[4], z[2], e['u']), me=(e['hidden'] if k == 'H' else e['hidden_fed'])[k], wiped=max(e['hidden_silent']['H'], e['hidden_swapped']['H']) if k == 'H' else e['hidden_fed_wiped'][k], alive=e['hidden_alive'][k], line=round((e['hidden'] if k == 'H' else e['hidden_fed'])[k] - FL.gap(e, k) + .15, 3)) for e in json.loads(z[0].with_suffix('.json').read_text())]
    except (OSError, ValueError, KeyError): return []
class Kid:
    def __init__(s, k, arm): s.k, s.arm, s.n, s.ends = k, arm, 0, []; s.new()
    def new(s):
        if s.n and s.hist: s.ends.append(bool(s.hist[-1]['al']))
        s.n += 1; z = newest(s.k, ('alone' if s.k == 'g' else 'tonight') if s.arm == 'new' else s.arm); s.ok = bool(z); s.net = z[1] if z else 'hebb'; s.who = dict(net=s.net, seed=z[3], at=time.strftime('%H:%M', time.localtime(z[0].stat().st_mtime)), rooms=len(z[2]), m=(record(s.k, s.arm if s.arm != 'new' else 'alone') or [{}])[-1].get('m', 0)) if z else {}
        s.p = {a: v[None] for a, v in FL.make(s.net, 1).state_dict().items() if a != 'eye'}
        if z and s.arm != 'new':
            try: s.p = {a: v.float()[None] for a, v in torch.load(z[0], weights_only=True, map_location='cpu').items() if a != 'eye'}
            except Exception: s.ok = False      # being written just now: next life
        s.g = I.torch.Generator().manual_seed(990000 + s.n); s.w = I.WORLDS[s.k](1, s.g, True); s.h = torch.zeros(1, 1, FL.HID[s.net]); s.felt = torch.zeros(1, I.D + 2 * I.A + 1); s.hist = []; s.t = s.dead = 0
    @torch.no_grad()
    def beat(s):
        if s.t >= I.L + 4 or (s.hist and not s.hist[-1]['al'] and s.t > s.dead + 4): s.new()
        s.t += 1
        if s.t > I.L or (s.hist and not s.hist[-1]['al']): return
        w = s.w; w.sense(); ob = (w.look, torch.stack([w.store, w.lamp], 1), s.felt, w.sound); al = w.alive.float(); s.h, lg, _, _ = FL.fwd(s.net, s.p, *[x[None, None] for x in ob], s.h); a = lg[0, 0].argmax(1); s0 = float(w.store[0]); base = w.drain + w.effort * float(a[0] < 3); ripe = [int(w.food[0]), round(min(1., float(w.since[0]) / float(w.tau[0])), 2)] if s.k == 'N' else None
        d = dict(c=((torch.stack([w.look[0, :, 0], w.look[0, :, 4], (w.look[0, :, 1] + w.look[0, :, 5]) * .7], 1) * 1.1 + .5).clamp(.05, .95) * 255).int().tolist(), x=(w.look[0].abs().sum(1) == 0).tolist(), b=int(w.best[0]), v=bool(w.sound.abs().sum() > 0), l=bool(w.lamp[0]))
        rw, e, ok, pr, _ = w.step(a); dv = float(w.store[0]) - s0; d.update(g=1 if dv > 1e-3 - base else -1 if dv < -base - 1e-3 and s0 > base + .01 else 0, r=ripe, a=int(a[0]), e=int(e[0]), ok=bool(ok[0]), p=bool(pr[0]), d=float(w.store[0]) - s0, s=float(w.store[0]), al=bool(w.alive[0])); s.hist.append(d); s.dead = s.t
        s.felt = torch.cat([I.F.pad(ob[0], (0, 0, 0, 1))[[0], e], FL.EYE[e], FL.EYE[a], rw[:, None] * 10], 1) * al[:, None]
ARMS = ('new', 'tonight', 'now', 'alone', 'long')
def infant():
    kids = {}
    while True:
        t0 = time.time()
        for k in KS:
            if not looked(k): continue
            for arm in ARMS:
                if k + arm not in kids: kids[k + arm] = Kid(k, arm)
                z = kids[k + arm]
                try: z.beat(); INF[k + arm] = dict(ok=z.ok, n=z.n, who=z.who, hist=list(z.hist), ends=z.ends[-10:])
                except Exception as e: print(k, arm, repr(e), flush=True); z.ok = False; INF[k + arm] = dict(ok=False, n=z.n, who=z.who, hist=[])
        time.sleep(max(.02, PACE[0] - (time.time() - t0)))
def now():
    """what is being reared: every infant whose record changed in the last 40 minutes"""
    o = []
    for f in I.OUT.glob('inf*.pt'):
        m = LOOK.match(f.name)
        if not m or time.time() - f.stat().st_mtime > 2400: continue
        try: H = json.loads(f.with_suffix('.json').read_text()); e = H[-1]; o.append(dict(net=m[2], rooms=m[3], seed=int(m[4]), at=time.strftime('%H:%M', time.localtime(f.stat().st_mtime)), m=lives(m[1], m[3], e['u']), score={k: v for k, v in e['hidden_fed'].items() if k in m[3]}))
        except (OSError, ValueError, KeyError, IndexError): pass
    return sorted(o, key=lambda x: (x['at'], x['rooms'], x['seed']), reverse=True)[:18]
class H(SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(V / 'web'), **k)
    def log_message(s, *a): pass
    def end_headers(s):
        if s.path in ('/', '/index.html'): s.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def do_GET(s):
        u = urllib.parse.urlparse(s.path); q = dict(urllib.parse.parse_qsl(u.query)); k = q.get('k', 'G'); k = k if k in KS and len(k) == 1 else 'G'
        if u.path == '/dog': SEEN['dog'] = time.time(); o = dict(DOG)
        elif u.path == '/infant':
            SEEN[k] = time.time(); PACE[0] = {'slow': 1.6, 'mid': .8, 'fast': .2}.get(q.get('pace'), .8); o = {arm: INF.get(k + arm) for arm in ARMS}
        elif u.path == '/curve': o = {arm: record(k, arm) for arm in ARMS[1:]}
        elif u.path == '/board': o = {j: dict(new=BORN[j], **{arm: (record(j, arm) or [None])[-1] for arm in ARMS[1:]}) for j in KS}
        elif u.path == '/now': o = now()
        else: return super().do_GET()
        b = json.dumps(o).encode(); s.send_response(200); s.send_header('Content-Type', 'application/json'); s.send_header('Cache-Control', 'no-store'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
if __name__ == '__main__':
    for f in (dog, infant): threading.Thread(target=f, daemon=True).start()
    print('http://localhost:8781', flush=True); ThreadingHTTPServer(('127.0.0.1', 8781), H).serve_forever()
