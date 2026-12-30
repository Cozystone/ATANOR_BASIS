"""Gathers the week six people lived in one house, as seen and heard from their own heads (EgoLife, huggingface.co/datasets/lmms-lab/EgoLife, MIT licence, open; faces are already covered by its makers).
One thirty-second piece at a time: fetch, check its SHA-256 against the one the site gives, keep a small copy (256x256, 10 looks a second, sound 24 kHz), drop the fetched file.  The clock and name written in the corners lie outside the round view and are blacked out when read (lives.py).
Days come in the order they were lived, all six people side by side.
python gather.py WORKERS [DAY..]"""
import sys, os, json, time, hashlib, subprocess, threading, queue, shutil, collections
R='D:/ATANOR-experiments/newborn/'; LIST=R+'egolife.json'; BASE='https://huggingface.co/datasets/lmms-lab/EgoLife/resolve/main/'
FREE=4e9      # stops by itself when less than this is left on the disk
def say(*x): print(time.strftime('%m-%d %H:%M:%S'),*x,flush=True)
def one(f):
    n=f['rfilename']; who,day,name=n.split('/'); out=f'{R}lives/{who}/{day}/{name[:-4]}.mkv'
    if os.path.exists(out): return 'had',0
    os.makedirs(os.path.dirname(out),exist_ok=True); t=f'{R}fetch/{name}'; o=t[:-4]+'.mkv'
    for k in range(6):
        r=subprocess.run(['curl','-sSL','--fail','--retry','4','--speed-limit','20000','--speed-time','40','-o',t,BASE+n],capture_output=True)
        if r.returncode==0 and hashlib.sha256(open(t,'rb').read()).hexdigest()==f['lfs']['sha256']: break
        time.sleep(5*(k+1))
    else:
        if os.path.exists(t): os.remove(t)
        return 'not fetched',0
    for hw in (1,0):      # the card first, the processor if the card refuses
        dec=['-hwaccel','cuda','-hwaccel_output_format','cuda'] if hw else []; vf='scale_cuda=256:256:interp_algo=lanczos,hwdownload,format=nv12,fps=10' if hw else 'fps=10,scale=256:256:flags=area,format=yuv420p'
        enc=['-c:v','hevc_nvenc','-preset','p5','-rc','vbr','-cq','36','-b:v','0','-bf','0'] if hw else ['-c:v','libx265','-preset','fast','-crf','30','-x265-params','log-level=none']
        r=subprocess.run(['ffmpeg','-v','error','-y',*dec,'-i',t,'-vf',vf,*enc,'-g','20','-c:a','libopus','-ac','1','-ar','24000','-b:a','24k',o],capture_output=True,text=True)
        if r.returncode==0 and os.path.getsize(o)>5000: break
    else:
        os.remove(t); return 'not shrunk '+r.stderr[-200:],0
    os.replace(o,out); os.remove(t); return 'kept',os.path.getsize(out)
def main():
    W=int(sys.argv[1]); days=sys.argv[2:]; s=[f for f in json.load(open(LIST,encoding='utf-8'))['siblings'] if f['rfilename'].endswith('.mp4') and f['rfilename'][0]=='A']
    per=collections.defaultdict(list)
    for f in s:
        who,day,name=f['rfilename'].split('/')
        if not days or day in days: per[day,who].append(f)
    q=queue.Queue(); n=0
    for day in sorted({d for d,_ in per}):
        L=[sorted(per[day,w],key=lambda f:f['rfilename']) for w in sorted({w for d,w in per if d==day})]
        for i in range(max(map(len,L))):
            for l in L:
                if i<len(l): q.put(l[i]); n+=1
    say('START',n,'pieces'); c=collections.Counter(); kept=[0]; lock=threading.Lock(); t0=time.time(); full=threading.Event()
    def work():
        while not full.is_set():
            try: f=q.get_nowait()
            except queue.Empty: return
            while shutil.disk_usage('D:/').free<FREE: say('the disk is nearly full: waiting'); time.sleep(120)      # Windows' own swap file on D: swells and shrinks by ten GB
            try: r,b=one(f)
            except Exception as e: r,b='broke '+repr(e)[:200],0
            with lock:
                c[r.split()[0] if r[:3]=='not' else r[:5]]+=1; kept[0]+=b; k=sum(c.values())
                if r not in('kept','had'): say(f['rfilename'],r)
                if k%200==0: say(f'{k}/{n}',dict(c),f'{kept[0]/1e9:.2f} GB kept, {c["kept"]/(time.time()-t0):.2f} pieces/s, day {f["rfilename"].split("/")[1]}, free {shutil.disk_usage("D:/").free/1e9:.1f} GB')
    T=[threading.Thread(target=work) for _ in range(W)]; [t.start() for t in T]; [t.join() for t in T]; say('END',dict(c),f'{kept[0]/1e9:.2f} GB, {time.time()-t0:.0f} s')
if __name__=='__main__': main()
