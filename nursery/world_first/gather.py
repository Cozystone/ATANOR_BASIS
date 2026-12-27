"""Fetches the rest of VGGSound (huggingface.co/datasets/Loie/VGGSound, 20 files of about 17 GB; the founder's yes, 12-27), one file at a time: fetch, check its SHA-256 against the one the site gives, keep only what the eye and ear receive, drop the fetched file.
Nothing is unpacked to disk: clips are read inside the archive.  Kept a part: pNN.eye (one small picture sheet a clip: 80 looks of 96x96, 8 by 10), pNN.ix (where each begins), pNN.ear.npy, pNN.txt (names).
python gather.py WORKERS PARTS..      part 'old' = the clips that were on this disk already"""
import sys, os, shutil, io, glob, json, time, hashlib, tarfile, subprocess, urllib.request, numpy as np, multiprocessing as mp, prep
OUT='D:/ATANOR-experiments/world-first/parts/'; TMP='D:/ATANOR-experiments/world-first/fetch/'; prep.S=E=96; Q=75; BASE='https://huggingface.co/datasets/Loie/VGGSound/resolve/main/'
def one(x):
    import cv2; name,b=x; o=prep.one(io.BytesIO(b) if b is not None else name)
    if o is None: return None
    s=o[0].reshape(8,10,E,E,3).transpose(0,2,1,3,4).reshape(8*E,10*E,3); return os.path.basename(name),cv2.imencode('.jpg',s[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,Q])[1].tobytes(),o[1]
def pictures(f):
    with tarfile.open(f,'r|gz') as t:
        for m in t:
            if m.isfile() and m.name.endswith('.mp4') and m.size<60_000_000: yield m.name,t.extractfile(m).read()
def shrink(items,part,pool,room):
    def fed():
        for x in items: room.acquire(); yield x
    names,ix,ear,at,lost=[],[0],[],0,0
    with open(OUT+part+'.eye.part','wb') as f:
        for o in pool.imap(one,fed(),chunksize=1):
            room.release()
            if o is None: lost+=1; continue
            f.write(o[1]); at+=len(o[1]); ix.append(at); names.append(o[0]); ear.append(o[2])
    np.save(OUT+part+'.ear.npy',np.stack(ear)); np.save(OUT+part+'.ix.npy',np.array(ix)); open(OUT+part+'.txt','w').write('\n'.join(names)); os.replace(OUT+part+'.eye.part',OUT+part+'.eye'); return len(names),lost,at/1e9
def fetch(n,want):
    f=TMP+n
    for k in range(40):
        if os.path.exists(f) and os.path.getsize(f)>=want['size']: return
        r=subprocess.run(['curl','-sSL','--fail','-C','-','--retry','5','--speed-limit','50000','--speed-time','60','-o',f,BASE+n]).returncode
        if r: say(n,'broke off',r); time.sleep(20)
def say(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
if __name__=='__main__':
    import threading; os.makedirs(OUT,exist_ok=True); os.makedirs(TMP,exist_ok=True); W=int(sys.argv[1]); room=threading.Semaphore(W*4)
    tree={x['path']:x for x in json.load(urllib.request.urlopen('https://huggingface.co/api/datasets/Loie/VGGSound/tree/main',timeout=60))}
    ahead=None
    with mp.Pool(W) as pool:
        for part in sys.argv[2:]:
            if os.path.exists(OUT+('old' if part=='old' else 'q'+part)+'.eye'): continue
            t=time.time()
            if part=='old':
                fs=sorted(glob.glob('D:/atanor_data/vggsound/*.mp4')+glob.glob('D:/atanor_data/vggsound_direct/**/*.mp4',recursive=True)); seen={}; [seen.setdefault(os.path.basename(f),f) for f in fs]; say('old',shrink(((f,None) for f in sorted(seen.values())),'old',pool,room),'%.0f s'%(time.time()-t)); continue
            n=f'vggsound_{part}.tar.gz'; f=TMP+n; want=tree[n]; ahead and ahead.join(); fetch(n,want)
            later=[p for p in sys.argv[sys.argv.index(part)+1:] if not os.path.exists(OUT+'q'+p+'.eye')]; ahead=None
            if later and shutil.disk_usage('D:/').free>45e9: k=f'vggsound_{later[0]}.tar.gz'; ahead=threading.Thread(target=fetch,args=(k,tree[k]),daemon=True); ahead.start()      # the next one comes while this one is shrunk, when there is room
            t1=time.time(); h=hashlib.sha256()
            with open(f,'rb') as g:
                for b in iter(lambda:g.read(1<<24),b''): h.update(b)
            if h.hexdigest()!=want['lfs']['oid']: say(n,'is not the file the site describes; dropped'); os.remove(f); continue
            o=shrink(pictures(f),'q'+part,pool,room)
            if o[1]>.1*(o[0]+o[1]): say(n,'too many lost, stopped; the fetched file stays',o); break
            os.remove(f); say(n,'fetched in %.0f s, shrunk in %.0f s, clips kept, lost, GB of eye:'%(t1-t,time.time()-t1),o)
    say('END')
