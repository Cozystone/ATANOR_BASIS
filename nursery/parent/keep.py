"""Checkpoints of the one life (12-27).  The life is never stopped to take one.
python parent/keep.py save NAME [why]   copy life + the brain it lives with + a line in the ledger, and read the copy back
python parent/keep.py list
python parent/keep.py back NAME         only for an accident, and only with the home stopped: puts the life back, after keeping the present one too.  Not for results we do not like."""
import sys, os, json, time, hashlib, shutil, torch, urllib.request as U
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D='parent/keep'; os.makedirs(D,exist_ok=True); LED=D+'/ledger.jsonl'; sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
def save(name,why=''):
    d=f'{D}/{name}'
    if os.path.exists(d): sys.exit('that name is taken; nothing is overwritten')
    os.makedirs(d); shutil.copy2('parent/life.pt',d+'/life.pt'); shutil.copy2('parent/diary.jsonl',d+'/diary.jsonl'); z=torch.load(d+'/life.pt',map_location='cpu',weights_only=False); shutil.copy2(z['brain'],d+'/brain.pt'); shutil.copy2('parent/home.py',d+'/home.py')
    ok=all(torch.isfinite(x).all() for x in z['st'] if torch.is_tensor(x) and x.is_floating_point()); r=dict(name=name,at=time.strftime('%m-%d %H:%M:%S'),looks=z['looks'],brain=z['brain'],sound=bool(ok),life=sha(d+'/life.pt'),brain_sha=sha(d+'/brain.pt'),why=why)
    open(LED,'a',encoding='utf-8').write(json.dumps(r,ensure_ascii=False)+'\n'); print(r)
def back(name):
    try: U.urlopen('http://127.0.0.1:8786/state?since=0',timeout=3); sys.exit('the home is running; stop it first')
    except OSError: pass
    r=[json.loads(l) for l in open(LED,encoding='utf-8')]; r=[x for x in r if x['name']==name][-1]; assert sha(f'{D}/{name}/life.pt')==r['life'] and sha(f'{D}/{name}/brain.pt')==r['brain_sha'],'the copy is damaged'
    save('before_back_'+time.strftime('%m%d_%H%M%S'),'the life as it was before going back to '+name); shutil.copy2(f'{D}/{name}/life.pt','parent/life.pt.new'); os.replace('parent/life.pt.new','parent/life.pt'); print('back at',name,r['looks'],'looks; brain',r['brain'])
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='save': save(a[1],' '.join(a[2:]))
    elif a[0]=='back': back(a[1])
    else: print(open(LED,encoding='utf-8').read())
