"""a stand-in for the home's door, plain python, to try the keeper on: same /state and /do; the 'child' stays with what fed, else tries the next thing.  python fake_door.py PORT LOOKS_A_SECOND SECONDS"""
import sys, json, time, threading; from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler; from urllib.parse import urlparse, parse_qs
PORT, HZ, END = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); C = ['red', 'blue', 'yellow']; LOG, LOCK, ASK, NOW = [], threading.Lock(), [], {}
def live():
    food, hand, n, fed = 1, 1, 0, 0
    while True:
        with LOCK: todo, ASK[:] = ASK[:], []
        for q in todo:
            if q['act'] == 'feed': food = C.index(q['thing'])
            with LOCK: LOG.append({'n': len(LOG), 'kind': q['act'], 'who': q['who'], 'thing': q.get('thing')})
        n += 1; ate = hand == food; fed += ate
        with LOCK: NOW.update(looks=n, belly=1., went=C[hand], ate=ate, feeds=C[food], alive=True, fed=fed)
        hand = hand if ate else (hand + 1) % 3; time.sleep(1 / HZ)
class Door(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def out(s, d): b = json.dumps(d).encode(); s.send_response(200); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        n = int(parse_qs(urlparse(s.path).query).get('since', ['0'])[0])
        with LOCK: d = {**NOW, 'log': LOG[n:][-40:], 'next': len(LOG)}
        s.out(d)
    def do_POST(s):
        q = json.loads(s.rfile.read(int(s.headers['Content-Length'])))
        with LOCK: ASK.append(q)
        s.out({'ok': True})
threading.Thread(target=live, daemon=True).start(); srv = ThreadingHTTPServer(('127.0.0.1', PORT), Door); threading.Timer(END, srv.shutdown).start(); srv.serve_forever(); print('looks', NOW['looks'], 'moves', len(LOG), 'on the food', round(NOW['fed'] / NOW['looks'], 3))
