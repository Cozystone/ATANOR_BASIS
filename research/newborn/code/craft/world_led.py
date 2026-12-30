# WRITTEN BY fast/make_led.py out of world_fast.py: do not mend here
"""Craftax (Matthews 2024, MIT) as a place to live: many bodies, each in its own world, no points handed on.
What the child gets: the picture of the land round it and nothing else.  Health, hunger, thirst, tiredness, the things it carries as numbers, the points and the list of deeds stay out here ; they go to the window and the notebook for US (rows of `ours`).
How the body feels (ours, given like a birth gift, founder 12-31: "not as numbers, let it come to know it naturally"): hunger closes the view in from the rim, thirst washes the colours out, tiredness blurs, a wound jolts the whole picture for one look.  Nothing says what any of it means.
A dead body is dead: another is born into another world.
  FREE=food or drink: a world where that need never falls (the twin that cuts one pressure and leaves the rest ; na 04:10)
  LAND=empties: a land has a herd of COWS (6) and no more, what is eaten does not come back ; LAND=borrowed: its twin, the land empties by another's grazing (land.py)
  BEASTS=0: a land without beasts that hurt ; BEASTS=.5: the first half of the places with beasts, the rest without
  FAST TWIN, written by fast/make.py out of world.py: the same world to the bit for the same seed and doings (fast/t_world.py), sooner.  1 the whole step goes to the card as one list of orders, loops too (XLA_FLAGS).  2 the land is drawn at one go (fast/draw_fast.py).  3 besides the old door a wide one: four lines straight to the Linux machine's own address (inside this computer only), named in world_PORT.ip ; door_fast.py knocks there.
  PARTS=2: the N bodies in two houses, doors PORT and PORT+1, so that one half's world turns while the other half is thought about (door_fast: ask, hear)
  python world_fast.py PORT N [BIG] [SEED]       one listener at a time ; asks: N int32 doings ; answers: N pictures 90x110x3, N ends (1 dead, 2 time out or the last enemy beaten), N x K ours [, one big picture of body 0]"""
import os,sys,socket,time; PORT,N=int(sys.argv[1]),int(sys.argv[2]); BIG=int(sys.argv[3]) if len(sys.argv)>3 else 0; SEED=int(sys.argv[4]) if len(sys.argv)>4 else 0
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE+'/fast'); os.environ.setdefault('XLA_FLAGS','--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false'); os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.15'); import numpy as np,jax,jax.numpy as jnp; PARTS=int(os.environ.get('PARTS',1)); N//=PARTS; from craftax.craftax_env import make_craftax_env_from_name; from craftax.craftax.renderer import make_craftax_pixel_renderer; from draw_fast import fast
import threading,select,subprocess
FREE,LAND,COWS=os.environ.get('FREE',''),os.environ.get('LAND',''),int(os.environ.get('COWS',6)); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import land as G; BEASTS=float(os.environ.get('BEASTS',1)); assert LAND in('','empties','borrowed'); env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; B=10; draw=fast(B); big=make_craftax_pixel_renderer(BIG) if BIG else None
y,x=jnp.meshgrid(jnp.linspace(-1,1,9*B),jnp.linspace(-1,1,11*B),indexing='ij'); rim=jnp.sqrt((x*x+y*y)/2)
def feel(s,hurt):      # the picture as it reaches the child
    p=draw(s)[:9*B,:11*B]; p=p/jnp.where(p.max()>1.5,255.,1.); low=lambda v: jnp.clip((5.-v)/5.,0,1); h,t,e=low(s.player_food),low(s.player_drink),low(s.player_energy)
    p=p*jnp.clip(1-1.6*h*jnp.clip((rim-.15*(1-h)+.05)/.7,0,1),0.03,1)[...,None]; p=p*(1-.9*t)+p.mean(-1,keepdims=True)*.9*t+.12*t
    q=jax.image.resize(jax.image.resize(p,(9,11,3),'linear'),p.shape,'linear'); p=p*(1-.85*e)+q*.85*e; p=jnp.where(hurt>0,jnp.clip(1-p,0,1)*.6+.4*jnp.roll(p,(4,-5),(0,1)),p); return (jnp.clip(p,0,1)*255).astype(jnp.uint8)
def ours(s):
    i=s.inventory; return jnp.concatenate([jnp.array([s.player_health,s.player_food,s.player_drink,s.player_energy,s.player_level,s.is_sleeping,s.light_level,s.timestep,i.wood,i.stone,i.coal,i.iron,i.diamond,i.sapling,i.pickaxe,i.sword,i.torches,s.player_position[0],s.player_position[1]],dtype=jnp.float32),s.achievements.astype(jnp.float32)])
from craftax.craftax.constants import SOLID_BLOCKS,BlockType,Action
DAY,MIX=int(os.environ.get('DAY',100)),float(os.environ.get('MIX',.3)); SOLID=jnp.zeros(64,bool).at[jnp.array(SOLID_BLOCKS)].set(True); DIR=jnp.array([[0,-1],[0,1],[-1,0],[1,0]]); YY,XX=jnp.meshgrid(jnp.arange(48),jnp.arange(48),indexing='ij'); assert not LAND
def parent(k,s,kind):      # what the parent wants the body to do now
    l=s.player_level; m=s.map[l]; p=s.player_position; c=s.passive_mobs; cow=jnp.zeros((48,48),bool).at[jnp.where(c.mask[l],c.position[l,:,0],99),jnp.where(c.mask[l],c.position[l,:,1],99)].set(True,mode='drop')
    goal=jnp.where(kind==0,m==BlockType.WATER.value,jnp.where(kind==1,cow,m==BlockType.TREE.value)); d=jnp.where(goal,jnp.abs(YY-p[0])+jnp.abs(XX-p[1]),999); i=jnp.argmin(d); ty,tx=YY.flatten()[i],XX.flatten()[i]
    q=(p+DIR).clip(0,47); wall=(SOLID[m[q[:,0],q[:,1]]]|cow[q[:,0],q[:,1]]|(m[q[:,0],q[:,1]]==BlockType.LAVA.value))&~goal[q[:,0],q[:,1]]; f=q[s.player_direction-1]; walk=jnp.argmin(jnp.abs(ty-q[:,0])+jnp.abs(tx-q[:,1])+50.*wall+2.*jax.random.uniform(k,(4,)))+1
    go=jnp.where(goal[f[0],f[1]],Action.DO.value,walk); go=jnp.where(goal.any(),go,-1)
    return jnp.select([kind==0,kind==1,kind==2,kind==3],[jnp.where(s.player_drink<9,go,-1),jnp.where(s.player_food<9,go,-1),jnp.where((s.player_energy<9)|s.is_sleeping,Action.SLEEP.value,-1),jnp.where((s.player_health<9)&(s.timestep>=4),Action.REST.value,-1)],go)
def daybreak(k,s,kind): v=jax.random.randint(k,(),2,5); return s.replace(player_drink=jnp.where(kind==0,v,s.player_drink).astype(s.player_drink.dtype),player_food=jnp.where(kind==1,v,s.player_food).astype(s.player_food.dtype),player_energy=jnp.where(kind==2,v,s.player_energy).astype(s.player_energy.dtype))
M=max(32,2*N); SMALL=jax.default_backend()=='cpu'
@jax.jit
def born(k): return jax.vmap(lambda k: env.reset(k,par)[1])(jax.random.split(k,M))
@jax.jit
def step(k,s,a,pool,at,land):      # everyone does one thing ; who ends leaves the place to a newborn in another world ; one drawing for all
    def one(k,s,a,kind):
        k,q1,q2,q3=jax.random.split(k,4); want=parent(q1,s,kind); lot=jax.random.randint(q2,(),0,43); made=jnp.where((a==99)|(a==98),jnp.where((want<0)|((a==99)&(jax.random.uniform(q3)<MIX)),lot,want),jnp.where(a>=200,0,a)); h=s.player_health; _,n,_,d,_=env.step(k,s,made,par); n=G.calm(n)
        n=n.replace(player_health=jnp.where((kind==3)&(n.timestep==4),n.player_health-4,n.player_health).astype(n.player_health.dtype)); d=d|(n.timestep>=DAY)|(a>=200); return n,d,(n.player_health<h-.5).astype(jnp.float32),jnp.concatenate([ours(n),jnp.stack([made,want,kind]).astype(jnp.float32)])
    k,q=jax.random.split(k); n,d,hurt,our=jax.vmap(one)(jax.random.split(k,N),s,a,land); land=jnp.where(a==205,jnp.arange(N)%5,jnp.where(a>=200,a-200,jnp.where(d,(land+1)%5,land))); src=(at+jnp.cumsum(d)-1)%M; new=jax.vmap(daybreak)(jax.random.split(q,N),jax.tree.map(lambda b:b[src],pool),land); n=jax.tree.map(lambda a,b: jnp.where(d.reshape((-1,)+(1,)*(a.ndim-1)),b,a),n,new)
    return n,jnp.where(d&(our[:,0]<=0),1,jnp.where(d,2,0)),jax.vmap(feel)(n,hurt*(1-d)),our,at+d.sum(),land
pack=lambda pic,d,our: jnp.concatenate([pic.reshape(-1),d.astype(jnp.uint8),jax.lax.bitcast_convert_type(our.astype(jnp.float32),jnp.uint8).reshape(-1)])
@jax.jit
def moment(key,s,a,pool,at,land): key,k=jax.random.split(key); s,d,pic,our,at,land=step(k,s,a,pool,at,land); return key,s,pack(pic,d,our),at,land      # all that goes over in one piece: every single fetch from the card costs 1.5 ms here, however small
first=jax.jit(jax.vmap(lambda s: (feel(s,0.),jnp.concatenate([ours(s),jnp.array([0.,-1.,0.])])))); bigone=jax.jit(lambda s: jnp.clip(big(jax.tree.map(lambda a:a[0],s)),0,255)) if BIG else None
def house(PORT,SEED):
    key=jax.random.PRNGKey(SEED); key,k=jax.random.split(key); state=jax.tree.map(lambda a:a[:N],born(k)); key,k=jax.random.split(key); pool=born(k); at=jnp.int32(0); used=0; land=jnp.arange(N,dtype=jnp.int32)%5; state=jax.vmap(daybreak)(jax.random.split(k,N),state,land); pic,our=first(state); died=np.zeros(N,np.uint8); np_=int(np.prod(pic.shape)); shape_=pic.shape; all_=np.asarray(pack(pic,jnp.asarray(died),our))
    LANES=4; kept=None
    def listen(ip,port,n): S=socket.socket(); S.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); S.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8<<20) if n>1 else None; S.bind((ip,port)); S.listen(n); return S
    S=listen('127.0.0.1',PORT,1); IP=subprocess.run(['hostname','-I'],capture_output=True,text=True).stdout.split()[0]; W=listen(IP,PORT,LANES); open(f'{HERE}/world_{PORT}.ip','w').write(IP)
    print('ready',PORT,N,'THE FIRST DAYS, a day',DAY,'wriggling',MIX,'free of',FREE or 'nothing','beasts',BEASTS,'land',(LAND+f' {COWS} cows') if LAND else 'as it was','pictures',pic.shape,'ours',our.shape,'big',bigone(state).shape if BIG else 0,jax.devices(),flush=True)
    def send(c):      # c: the lines of the one who listens ; the pictures are cut evenly among them, all else goes by the first
        v=memoryview(np.ascontiguousarray(all_)); p=v[:np_]; rest=bytes(v[np_:])
        if BIG: b=np.asarray(bigone(state)); rest+=(b*255 if b.max()<=1.5 else b).astype(np.uint8).tobytes()
        m=-(-len(p)//len(c)); bad=[]
        def one(i):
            try: c[i].sendall(p[i*m:(i+1)*m]); i or c[0].sendall(rest)
            except OSError as e: bad.append(e)
        th=[threading.Thread(target=one,args=(i,)) for i in range(1,len(c))]; [q.start() for q in th]; one(0); [q.join() for q in th]
        if bad: raise bad[0]
    while True:
        l=select.select([S,W],[],[])[0][0]; c=[l.accept()[0] for _ in range(LANES if l is W else 1)]; [q.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1) for q in c]; shp=bigone(state).shape if BIG else (0,0,0)
        try:
            if l is W: c=[q for _,q in sorted(((q.recv(1)[0],q) for q in c),key=lambda z:z[0])]      # each line says its number first
            c[0].sendall(np.array([N,pic.shape[1],pic.shape[2],our.shape[1],shp[0],shp[1]],np.int32).tobytes()); send(c)
            while True:
                b=b''
                while len(b)<4*N:
                    z=c[0].recv(4*N-len(b))
                    if not z: raise ConnectionError
                    b+=z
                a=np.frombuffer(b,np.int32); then=None
                if a[0]>=1000: kept=key if kept is None else kept; j,q=divmod(int(a[0])-1000,10); key,z=jax.random.split(jax.random.PRNGKey(770000+10*j+q)); pool=born(z); at=jnp.int32(0); used=0; a=np.full(N,200+q,np.int32)
                elif a[0]==205 and kept is not None: key,z=jax.random.split(kept); kept=None; pool=born(z); at=jnp.int32(0); used=0
                if used+N>M: then,q=jax.random.split(jax.random.split(key)[0]); pool=born(q); at=jnp.int32(0); used=0      # never two lives in the same world
                key,state,blob,at,land=moment(key,state,a,pool,at,land); all_=np.asarray(blob); key=key if then is None else then; used+=int((all_[np_:np_+N]>0).sum())
                send(c)
        except (ConnectionError,OSError,IndexError): [q.close() for q in c]; print('listener gone',flush=True)
if PARTS==1: house(PORT,SEED)
else: [threading.Thread(target=house,args=(PORT+i,SEED+1000*i)).start() for i in range(PARTS)]
