"""the Windows side of world_fast.py: the wide door, straight into memory the card can fetch from by itself (maker).  Same words as door.Door: .now, .do(a), .N ..."""
import socket,threading,os,time,numpy as np,torch; from door import DOINGS,OURS,Door
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
class Wide(Door):
    def __init__(s,port,wait=180,lanes=4,pin=True):
        t=time.time()
        while True:
            try:
                ip=open(f'{HERE}world_{port}.ip').read().strip(); s.l=[]
                for i in range(lanes): c=socket.socket(); c.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,8<<20); c.settimeout(5); c.connect((ip,port)); c.settimeout(120); c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1); c.sendall(bytes([i])); s.l.append(c)
                s.c=s.l[0]; s.N,s.h,s.w,s.k,s.H,s.W=np.frombuffer(s.get(24),np.int32).tolist(); break
            except (OSError,ConnectionError):
                if time.time()-t>wait: raise
                time.sleep(1)
        n=s.N*s.h*s.w*3; s.m=-(-n//lanes); s.two=[torch.zeros(s.N,s.h,s.w,3,dtype=torch.uint8) for _ in range(2)]; s.two=[q.pin_memory() for q in s.two] if pin else s.two; s.at=0; s.n=n; s.now=s.read()
    def into(s,c,v):
        i=0
        while i<len(v):
            z=c.recv_into(v[i:])
            if not z: raise ConnectionError
            i+=z
    def ask(s,a): s.c.sendall(np.asarray(a,np.int32).tobytes())      # say the doings and go on with something else ; hear() fetches what came of them
    def hear(s): s.now=s.read(); return s.now
    def read(s):      # two pictures' room by turns: the last one stays whole while the next comes in ; pic is a tensor in pinned memory (s.pin), and the same as numpy
        s.at^=1; s.pin=s.two[s.at]; p=s.pin.numpy(); v=memoryview(p).cast('B'); bad=[]
        def one(i):
            try: s.into(s.l[i],v[i*s.m:(i+1)*s.m])
            except Exception as e: bad.append(e)
        th=[threading.Thread(target=one,args=(i,)) for i in range(1,len(s.l))]; [q.start() for q in th]; one(0); [q.join() for q in th]
        if bad: raise bad[0]
        d=np.frombuffer(s.get(s.N),np.uint8); o=np.frombuffer(s.get(4*s.N*s.k),np.float32).reshape(s.N,s.k); s.big=np.frombuffer(s.get(s.H*s.W*3),np.uint8).reshape(s.H,s.W,3) if s.H else None; return p,d,o
