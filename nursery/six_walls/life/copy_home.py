"""(A COPY of the home for trying things on, seat life 12-30: port 8798, its own saved life and diary in life_home, faster looks with HURRY=looks a second.  Not the child.)
Home (12-26): one child that goes on living, one look a second, while people come and go.  A page for the founder's eyes and Claude's, and a door for words: whoever is there may name, call, and set out food.
GET / the page   GET /state?since=N what happened   POST /do {"who":"claude","act":"name|call|feed|swap|habit","thing":"red"}
Told to the child: only the sound of the word and whether somebody calls.  Nothing it does is paid by us; food is food.  Its wires are not changed here.  Kept from starving at a belly of .2, as in its childhood.  The life is saved every minute to parent/life.pt and goes on from there."""
import sys, os, json, time, threading; BRAIN = sys.argv[1] if len(sys.argv) > 1 else 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; PORT = 8798; HURRY = float(os.environ.get('HURRY', 1)); HERE = 'WORK/nursery/parent'; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler; from urllib.parse import urlparse, parse_qs
import torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as f_
DEV, OP = I.DEV, 1901858568; COL = ['red', 'blue', 'yellow']; WORD = ['moloo', 'keeto', 'bola']; WID = [0, 1, 3]; LIFE = 'WORK/life_home/copy_life.pt'; LOG, LOCK, ASK = [], threading.Lock(), []; NOW = {}
def note(kind, **k):
    with LOCK: LOG.append({'n': len(LOG), 'at': time.strftime('%H:%M:%S'), 'kind': kind, **k})
    with open('WORK/life_home/copy_diary.jsonl', 'a', encoding='utf-8') as f: f.write(json.dumps({'day': time.strftime('%m-%d'), **LOG[-1]}, ensure_ascii=False) + '\n')
@torch.no_grad()
def live():
    p = J.load([BRAIN]); g = torch.Generator(device=DEV).manual_seed(int(time.time())); w = R8.W8(1, g, True); w.base = eye8.look(torch.tensor([[[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]], device=DEV)); w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.o[:] = torch.arange(3, device=DEV); w.drain[:] = .05; w.floor = .2; st = J.fresh(1, 1, opts=OP); felt = torch.zeros(1, 17, device=DEV); V = talk.voices()[1]; mean = torch.zeros(3, 8, device=DEV); heard = [0, 0, 0]; M0 = torch.load('body/ear/mean0.pt').to(DEV); met, looks, habit, quiet_ = None, 0, True, 0; ev = lambda x: x.view(1, 1, *x.shape[1:]).float()
    if os.path.exists(LIFE): z = torch.load(LIFE, map_location=DEV, weights_only=False); st, felt, mean, heard, looks = z['st'], z['felt'], z['mean'], z['heard'], z['looks']; w.role, w.o, w.store = z['role'], z['o'], z['store']; note('woke', looks=looks)
    else: note('born', brain=os.path.basename(BRAIN))
    while True:
        t0 = time.time(); said = None; call = False
        with LOCK: todo, ASK[:] = ASK[:], []
        for q in todo:
            k = COL.index(q['thing']) if q.get('thing') in COL else None
            if q['act'] == 'feed' and k is not None: w.role[0] = torch.tensor([0 if j == k else 1 + (j - k) % 3 // 2 for j in range(3)], device=DEV); note('feed', who=q['who'], thing=COL[k])
            elif q['act'] == 'swap': w.o = w.o.roll(1, 1); note('swap', who=q['who'])
            elif q['act'] == 'habit': habit = bool(q.get('on')); note('habit', who=q['who'], on=habit)
            elif q['act'] in ('name', 'call') and k is not None: said, call, by = k, q['act'] == 'call', q['who']
        if said is None and habit and met is not None: said, by = met, 'habit'
        quiet_ = 0 if todo else quiet_ + 1
        if quiet_ and quiet_ % 300 == 0: st = (torch.zeros_like(st[0]), *st[1:]); note('nap')      # sleep (12-26 05:50, given by hand): after five minutes in which nobody did anything the thinking core lies down blank; both memories, the ear and the hand are kept.  Measured: after 1000 dull seconds calls are understood .35, with the core made new .82
        w.t = 0 if w.t > 60 else w.t; w.sense(); snd = torch.zeros(1, 8, device=DEV)
        if said is not None: x = V[WID[said], int(torch.randint(0, 9, (1,), generator=g, device=DEV))]; heard[said] += 1; mean[said] += (x - mean[said]) / min(heard[said], 20); known = [i for i in range(3) if heard[i]]; k_ = min(sum(heard), 60); x = x - (20 * M0 + k_ * mean[known].mean(0)) / (20 + k_); snd = 1.4 * f_.normalize(x, dim=0)[None]
        lg, v, _, st = J.beat(p, ev(w.look), ev(w.store), ev(torch.full((1,), float(call), device=DEV)), ev(snd), ev(felt), st, OP); pr = lg[0, 0].softmax(0).tolist(); a = lg.reshape(1, 4).argmax(1); al = w.alive.clone(); look = w.look.clone(); order = w.o[0].tolist(); feeds = int(w.role[0].argmin()); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour, al); e = int(e); met = order[e] if e < 3 else None; looks += 1
        if call: note('call', who=by, word=WORD[said], thing=COL[said], went=COL[met] if met is not None else 'rest', right=met == said)
        elif said is not None and by != 'habit': note('name', who=by, word=WORD[said], thing=COL[said])
        with LOCK: NOW.update(looks=looks, belly=round(float(w.store), 2), order=[COL[j] for j in order], lean=[round(x, 2) for x in pr], went=COL[met] if met is not None else 'rest', ate=met == feeds, feeds=COL[feeds], said=WORD[said] if said is not None else '', by=by if said is not None else '', call=call, alive=bool(w.alive[0]), habit=habit, heard=dict(zip(WORD, heard)), at=time.strftime('%H:%M:%S'), took=round(time.time() - t0, 3))
        if looks % 60 == 0: torch.save(dict(brain=BRAIN, st=st, felt=felt, mean=mean, heard=heard, looks=looks, role=w.role, o=w.o, store=w.store), LIFE + '.new'); os.replace(LIFE + '.new', LIFE)
        time.sleep(max(0, 1 / HURRY - (time.time() - t0)))
class Door(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def out(s, b, t='application/json'): b = b if isinstance(b, bytes) else json.dumps(b, ensure_ascii=False).encode(); s.send_response(200); s.send_header('Content-Type', t + '; charset=utf-8'); s.send_header('Cache-Control', 'no-store'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        u = urlparse(s.path)
        if u.path == '/state': n = int(parse_qs(u.query).get('since', ['0'])[0]); LOCK.acquire(); d = {**NOW, 'log': LOG[n:][-40:], 'next': len(LOG)}; LOCK.release(); return s.out(d)
        s.out(open(os.path.join(HERE, 'home.html'), 'rb').read(), 'text/html')
    def do_POST(s):
        if s.headers.get('Origin') not in (None, f'http://localhost:{PORT}', f'http://127.0.0.1:{PORT}') or 'json' not in s.headers.get('Content-Type', ''): return s.send_error(403)
        q = json.loads(s.rfile.read(min(int(s.headers.get('Content-Length', 0)), 2000))); q = {'who': 'claude' if q.get('who') == 'claude' else 'founder', 'act': str(q.get('act')), 'thing': q.get('thing'), 'on': q.get('on')}
        with LOCK: ASK.append(q)
        s.out({'ok': True})
threading.Thread(target=live, daemon=True).start(); print(f'home on http://localhost:{PORT}', flush=True); ThreadingHTTPServer(('127.0.0.1', PORT), Door).serve_forever()
