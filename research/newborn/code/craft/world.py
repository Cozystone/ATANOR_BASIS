"""Craftax (Matthews 2024, MIT) as a place to live: many bodies, each in its own world, no points handed on.
What the child gets: the picture of the land round it and nothing else.  Health, hunger, thirst, tiredness, the things it carries as numbers, the points and the list of deeds stay out here ; they go to the window and the notebook for US (rows of `ours`).
How the body feels (ours, given like a birth gift, founder 12-31: "not as numbers, let it come to know it naturally"): hunger closes the view in from the rim, thirst washes the colours out, tiredness blurs, a wound jolts the whole picture for one look.  Nothing says what any of it means.
A dead body is dead: another is born into another world.
  FREE=food or drink: a world where that need never falls (the twin that cuts one pressure and leaves the rest ; na 04:10)
  LAND=empties: a land has a herd of COWS (6) and no more, what is eaten does not come back ; LAND=borrowed: its twin, the land empties by another's grazing (land.py)
  BEASTS=0: a land without beasts that hurt ; BEASTS=.5: the first half of the places with beasts, the rest without
  python world.py PORT N [BIG] [SEED]       one listener at a time ; asks: N int32 doings ; answers: N pictures 90x110x3, N ends (1 dead, 2 time out or the last enemy beaten), N x K ours [, one big picture of body 0]"""
import os,sys,socket,time; PORT,N=int(sys.argv[1]),int(sys.argv[2]); BIG=int(sys.argv[3]) if len(sys.argv)>3 else 0; SEED=int(sys.argv[4]) if len(sys.argv)>4 else 0
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false'); os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.15'); import numpy as np,jax,jax.numpy as jnp; from craftax.craftax_env import make_craftax_env_from_name; from craftax.craftax.renderer import make_craftax_pixel_renderer
FREE,LAND,COWS=os.environ.get('FREE',''),os.environ.get('LAND',''),int(os.environ.get('COWS',6)); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import land as G; BEASTS=float(os.environ.get('BEASTS',1)); assert LAND in('','empties','borrowed'); env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; B=10; draw=make_craftax_pixel_renderer(B); big=make_craftax_pixel_renderer(BIG) if BIG else None
y,x=jnp.meshgrid(jnp.linspace(-1,1,9*B),jnp.linspace(-1,1,11*B),indexing='ij'); rim=jnp.sqrt((x*x+y*y)/2)
def feel(s,hurt):      # the picture as it reaches the child
    p=draw(s)[:9*B,:11*B]; p=p/jnp.where(p.max()>1.5,255.,1.); low=lambda v: jnp.clip((5.-v)/5.,0,1); h,t,e=low(s.player_food),low(s.player_drink),low(s.player_energy)
    p=p*jnp.clip(1-1.6*h*jnp.clip((rim-.15*(1-h)+.05)/.7,0,1),0.03,1)[...,None]; p=p*(1-.9*t)+p.mean(-1,keepdims=True)*.9*t+.12*t
    q=jax.image.resize(jax.image.resize(p,(9,11,3),'linear'),p.shape,'linear'); p=p*(1-.85*e)+q*.85*e; p=jnp.where(hurt>0,jnp.clip(1-p,0,1)*.6+.4*jnp.roll(p,(4,-5),(0,1)),p); return (jnp.clip(p,0,1)*255).astype(jnp.uint8)
def ours(s):
    i=s.inventory; return jnp.concatenate([jnp.array([s.player_health,s.player_food,s.player_drink,s.player_energy,s.player_level,s.is_sleeping,s.light_level,s.timestep,i.wood,i.stone,i.coal,i.iron,i.diamond,i.sapling,i.pickaxe,i.sword,i.torches,s.player_position[0],s.player_position[1]],dtype=jnp.float32),s.achievements.astype(jnp.float32)])
M=max(32,2*N); SMALL=jax.default_backend()=='cpu'
@jax.jit
def born(k): return jax.vmap(lambda k: env.reset(k,par)[1])(jax.random.split(k,M))
@jax.jit
def step(k,s,a,pool,at,land):      # everyone does one thing ; who ends leaves the place to a newborn in another world ; one drawing for all
    def one(k,s,a,less,wild): h=s.player_health; b=s; _,n,_,d,_=env.step(k,s,a,par); n=n.replace(player_food=9,player_hunger=0.) if 'food' in FREE else n; n=n.replace(player_drink=9,player_thirst=0.) if 'drink' in FREE else n; n,g=G.graze(k,b,n,less,COWS,LAND=='empties') if LAND else (n,0); n=n if BEASTS>=1 else jax.tree.map(lambda p,q: jnp.where(wild,p,q),n,G.calm(n)); return n,d,(n.player_health<h-.5).astype(jnp.float32),ours(n),g
    n,d,hurt,our,g=jax.vmap(one)(jax.random.split(k,N),s,a,land,jnp.arange(N)<BEASTS*N); land=G.after(land,g,d,LAND=='empties') if LAND else land; src=(at+jnp.cumsum(d)-1)%M; n=jax.tree.map(lambda a,b: jnp.where(d.reshape((-1,)+(1,)*(a.ndim-1)),b[src],a),n,pool); return n,jnp.where(d&(our[:,0]<=0),1,jnp.where(d,2,0)),jax.vmap(feel)(n,hurt*(1-d)),our,at+d.sum(),land
first=jax.jit(jax.vmap(lambda s: (feel(s,0.),ours(s)))); bigone=jax.jit(lambda s: jnp.clip(big(jax.tree.map(lambda a:a[0],s)),0,255)) if BIG else None
key=jax.random.PRNGKey(SEED); key,k=jax.random.split(key); state=jax.tree.map(lambda a:a[:N],born(k)); key,k=jax.random.split(key); pool=born(k); at=jnp.int32(0); used=0; land=jnp.zeros(N,jnp.int32); pic,our=first(state); died=np.zeros(N,np.uint8)
S=socket.socket(); S.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); S.bind(('127.0.0.1',PORT)); S.listen(1); print('ready',PORT,N,'free of',FREE or 'nothing','beasts',BEASTS,'land',(LAND+f' {COWS} cows') if LAND else 'as it was','pictures',pic.shape,'ours',our.shape,'big',bigone(state).shape if BIG else 0,jax.devices(),flush=True)
def send(c):
    o=[np.asarray(pic).tobytes(),died.tobytes(),np.asarray(our,np.float32).tobytes()]
    if BIG: b=np.asarray(bigone(state)); b=(b*255 if b.max()<=1.5 else b).astype(np.uint8); o.append(b.tobytes())
    c.sendall(b''.join(o))
while True:
    c,_=S.accept(); c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1); shp=bigone(state).shape if BIG else (0,0,0); c.sendall(np.array([N,pic.shape[1],pic.shape[2],our.shape[1],shp[0],shp[1]],np.int32).tobytes()); send(c)
    try:
        while True:
            b=b''
            while len(b)<4*N:
                z=c.recv(4*N-len(b))
                if not z: raise ConnectionError
                b+=z
            a=jnp.asarray(np.frombuffer(b,np.int32)); key,k=jax.random.split(key)
            if used+N>M: key,q=jax.random.split(key); pool=born(q); at=jnp.int32(0); used=0      # never two lives in the same world
            state,d,pic,our,at,land=step(k,state,a,pool,at,land); died=np.asarray(d).astype(np.uint8); used+=int((died>0).sum())
            send(c)
    except (ConnectionError,OSError): c.close(); print('listener gone',flush=True)
