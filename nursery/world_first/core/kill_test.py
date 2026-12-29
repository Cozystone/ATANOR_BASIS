"""Switch ember off by force at random moments, many times, sometimes spoiling one of its two copies as well; then compare it, bit for bit, with a twin that was never switched off.
   python kill_test.py KILLS DEAF(0/1) SPOIL(share of kills)"""
import subprocess,os,sys,random,time,shutil,re
K,deaf,spoil=int(sys.argv[1]),sys.argv[2],float(sys.argv[3]); here=os.path.dirname(os.path.abspath(__file__)); exe=os.path.join(here,os.environ.get('EMBER_EXE','ember.exe')); d=os.path.join(here,'out',os.environ.get('EMBER_TAG','')+f'kill_{deaf}_{int(spoil*100)}'); shutil.rmtree(d,ignore_errors=True)
env=dict(os.environ,EMBER_DIR=d,EMBER_MS='1',EMBER_FAKE='1',EMBER_DEAF=deaf,EMBER_KEEP='1',EMBER_SAVE='700',EMBER_SEED='7'); random.seed(5); N=subprocess.CREATE_NO_WINDOW; t0=time.time(); spoilt=0; away=0.
run=lambda *a:subprocess.run([exe,*a],env=env,capture_output=True,text=True,creationflags=N).stdout.strip()
for k in range(K):
    p=subprocess.Popen([exe,'run'],env=env,creationflags=N); time.sleep(random.uniform(.02,1.6)); p.kill(); p.wait()
    if random.random()<spoil:                                             # the newer copy is damaged while it is off
        f=[os.path.join(d,x) for x in ('soul_a','soul_b')]; f=max((x for x in f if os.path.exists(x)),key=os.path.getmtime); n=os.path.getsize(f)
        with open(f,'r+b') as h:
            if random.random()<.5: h.truncate(random.randrange(n))
            else: h.seek(random.randrange(n)); h.write(os.urandom(64))
        spoilt+=1
    w=random.uniform(0,.8); away+=w; time.sleep(w)
p=subprocess.Popen([exe,'run'],env=env,creationflags=N); time.sleep(1.5); run('stop'); p.wait(20); a=run('look'); b=run('twin'); h=lambda s:re.search(r'state (\w+)',s).group(1)
print(f'{K} kills, {spoilt} times the newer copy was spoilt, {time.time()-t0:.0f} s\n  survivor: {a}\n  twin    : {b}\n  the same to the last bit: {h(a)==h(b)}'); x=open(os.path.join(d,'diary.txt')).read(); print('  born',x.count('  born'),'| woken',x.count('woken'),'| unreadable',x.count('unreadable'),'| mended',x.count('broke inside'))
