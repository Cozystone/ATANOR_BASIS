"""python view.py NAME PORT     a window on the child, read-only.  A copy of its newest brain (out/NAME.pt, taken up again whenever it is saved) lives here at the pace of real time, 7.5 looks a second, on the processor.  The rearing itself is not touched.  It lives only while somebody watches.
Served on this computer only, under a path nobody can guess (out/view_key.txt); an outside link is a tunnel to this one page.  Nothing can be sent in."""
import sys, os, re, json, time, base64, threading, secrets, collections, numpy as np, torch, torch.nn.functional as F, cv2; from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler; from urllib.parse import urlparse, parse_qs
import worlds, bodies; from cere import Cere
NAME,PORT=sys.argv[1],int(sys.argv[2]); D='D:/ATANOR-experiments/world-first/'; torch.set_num_threads(2); K=D+'out/view_key.txt'
if not os.path.exists(K): open(K,'w').write(secrets.token_urlsafe(9))
KEY=open(K).read().strip(); LOG=collections.deque(maxlen=120); STATE={'n':0,'asked':time.time(),'tests':[0,0]}; PAGE=open(D+'view.html',encoding='utf-8').read()
def pic(x,q=72): return base64.b64encode(cv2.imencode('.webp',x[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,q])[1]).decode()
def growth():
    t=open(D+f'out/{NAME}.txt',encoding='utf-8',errors='replace').read(); a=[float(x) for x in re.findall(r'by the change it foresees: [\d.]+ [\d.]+ [\d.]+ ([\d.]+)',t)]; s=re.findall(r' (\d+)/(\d+) [\d.]+/s',t); return {'hand':a,'at':[int(s[-1][0]),int(s[-1][1])] if s else [0,1]}
def live():
    m=Cere().eval(); mem=m.start(1,'cpu'); tried={}; born=None; g=np.random.default_rng(); h=m.fresh(1,'cpu'); did=0; stay=0; known=False; w=None; last=None; E=[]; due=time.time(); test=None
    while True:
        if time.time()-STATE['asked']>40: time.sleep(.3); due=time.time(); continue
        f=D+f'out/{NAME}.pt'; at=os.path.getmtime(f) if os.path.exists(f) else None
        if at and at!=born and time.time()-at>3:
            try: m.load_state_dict(torch.load(f,weights_only=True,map_location='cpu')); born=at; E=[]
            except Exception as e: print('not read yet',e,flush=True)
        if stay<=0: known=not known; w=bodies.Body(worlds.lived() if known else worlds.KEPT,int(g.integers(1<<30)),True); w.left=10**9; w.rest=.1; stay=450; tried={}; E=[]; test=None
        stay-=1; i=w.now; e,a,did=w.move(i); tried[i]=tried.get(i,0)+1; big=w.big; w.next(); nxt=int(w.name5[w.now]); T=lambda x:torch.from_numpy(x)[None,None]
        with torch.no_grad():
            v,s=m.sense(T(e),T(a),None if last is None else torch.from_numpy(last)[None]); mk=F.normalize(m.is_eye(v)[0,0].float(),dim=-1); y0,h=m.live(v,s,h,did=torch.tensor([[did]])); tr=m.lay(mem,y0,v,torch.tensor([[did]])); mem=m.keep(tr); y0=y0[0]; y=m.about(y0,torch.tensor([nxt]),tr)[0]; p1,p4=m.ahead(y,0),m.ahead(y,2)
            r={'n':STATE['n']+1,'img':pic(big),'act':int(w.real[i]),'five':[[int(w.real[k]),tried.get(k,0)] for k in range(5)],'made':i,'ear':[int(x) for x in a.mean(0).reshape(16,4).mean(1)],'world':w.name.replace('_',' '),'known':known,'stay':450-stay}
            if len(E)>12: q=torch.stack([x[0] for x in E]); r['off']=round(float((q[-60:]@E[-1][1]>mk@E[-1][1]).float().mean()),3)      # the share of the last 60 moments it had held likelier than what really came
            if len(E)>20 and STATE['n']%2==0: j=int((q[:-4]@E[-4][2]).argmax()); r['fore']=E[j][3]      # half a second ago it foresaw this for now (picked among what it saw here)
            E.append((mk,p1,p4,r['img'])); E=E[-450:]
            if stay%38==0 and stay<410:      # the hand's exam, live: two acts from this very moment
                for _ in range(8):
                    x,z=[int(k) for k in g.choice(5,2,replace=False)]
                    if min(tried.get(x,0),tried.get(z,0))<6: continue      # both have been tried in this body
                    st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); fx=w.move(x)[0]; bx=w.big; w.ale.restoreState(st); w.tail=tail.copy(); fz=w.move(z)[0]; bz=w.big; w.ale.restoreState(st); w.tail=tail.copy()
                    if (np.abs(fx.astype(int)-fz).max(2)>40).sum()<6: continue
                    q_=[m.coming(m.about(y0,torch.tensor([int(w.name5[k])]),tr))[0] for k in (x,z)]; P=[m.came(m.sense(T(o),T(a),torch.from_numpy(e)[None])[0][0,0]-v[0,0]) for o in (fx,fz)]
                    ok=bool(((q_[0]-q_[1])*(P[0]-P[1])).sum()>0); k=STATE.setdefault('new' if not known else 'old',[0,0]); k[0]+=ok; k[1]+=1; r['test']={'a':int(w.real[x]),'b':int(w.real[z]),'ia':pic(bx),'ib':pic(bz),'ok':ok}; break
        last=e; STATE['n']+=1; r['tally']={'new':STATE.get('new',[0,0]),'old':STATE.get('old',[0,0])}; LOG.append(r); due+=8/60; time.sleep(max(0,due-time.time())); due=max(due,time.time()-1)
class Web(BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def out(s,b,kind,code=200): s.send_response(code); s.send_header('Content-Type',kind); s.send_header('Content-Length',str(len(b))); s.send_header('Cache-Control','no-store'); s.send_header('X-Robots-Tag','noindex, nofollow'); s.send_header('Referrer-Policy','no-referrer'); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        u=urlparse(s.path)
        if u.path==f'/{KEY}/': return s.out(PAGE.encode(),'text/html; charset=utf-8')
        if u.path==f'/{KEY}/live':
            STATE['asked']=time.time(); q=parse_qs(u.query).get('n',['0'])[0]; n=int(q) if q.isdigit() else 0; L=list(LOG); f=[r for r in L if r['n']>n][-24:]
            return s.out(json.dumps({'f':f,'g':growth()}).encode(),'application/json')
        s.out(b'','text/plain',404)
if __name__=='__main__': threading.Thread(target=live,daemon=True).start(); print('window open',flush=True); ThreadingHTTPServer(('127.0.0.1',PORT),Web).serve_forever()
