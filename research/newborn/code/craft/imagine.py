"""A RULER, NOT THE CHILD.  Evolution INSIDE the head: many might-be futures are born by variation, those that go out are gone, those left have offspring ; one of the living, drawn evenly, moves the body.  Nobody says "live", nothing is paid.
Here the imagination is PERFECT (the world itself is copied and run on, with other dice): so this asks only whether the PRINCIPLE has a ceiling worth climbing to (check the ceiling first).  A child would have to learn the imagination.
 rules   dice      no imagination
         out       a future that goes out is replaced by a copy of a living one
         out+room  besides, futures that have come to the SAME LOOK share one place (two of a kind do not both fit), so different ones multiply
 habit   0: futures are made by dice for ever ;  1: what the survivors did becomes the habit from which the next futures are made (a table: what stands before me -> doing), begun as dice.  Imagination -> who is left -> habit -> imagination.
 look    place, what is carried, and the needs only as far as they show (below 5)
python imagine.py RULE HABIT BODIES FUTURES DEEP LONGEST SEED"""
import os,sys,time; os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.3'); import numpy as np,jax,jax.numpy as jnp; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import land as G; from craftax.craftax_env import make_craftax_env_from_name
RULE,HAB,B,P,L,LONG,SEED=sys.argv[1],int(sys.argv[2]),*[int(v) for v in sys.argv[3:8]]; K,R,ETA=4,8,float(os.environ.get('ETA',.05)); env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; A=43; KIND=40; TO=jnp.array([[0,0],[0,-1],[0,1],[-1,0],[1,0]])
one=lambda k,s,a: G.calm(env.step(k,s,a,par)[1]); many=jax.vmap(one)
def front(s):      # what stands before her: a kind of ground, or a beast to eat
    q=s.player_position+TO[s.player_direction]; l=s.player_level; y,x=jnp.clip(q[0],0,47),jnp.clip(q[1],0,47); m=s.passive_mobs; cow=(jnp.all(m.position[l]==q,-1)&m.mask[l]).any(); return jnp.where(cow,KIND-1,jnp.clip(s.map[l,y,x],0,KIND-2)).astype(jnp.int32)
def look(s):
    i=s.inventory; low=lambda v: jnp.minimum(v,5).astype(jnp.uint32); h=jnp.uint32(17)
    for v in(s.player_position[0],s.player_position[1],s.player_level,i.wood,i.stone,i.coal,i.iron,i.diamond,i.sapling,i.pickaxe,i.sword,i.torches,low(s.player_food),low(s.player_drink),low(s.player_energy)): h=(h^jnp.asarray(v).astype(jnp.uint32))*jnp.uint32(16777619)
    return h
def dream(k,s,H):      # one body: P futures, L deep ; gives the first K doings of one that is left, and what the living did
    S=jax.tree.map(lambda a: jnp.broadcast_to(a,(P,)+a.shape),s); hist=jnp.zeros((P,L,2),jnp.int8)
    def go(c,t):
        S,hist,k=c; k,a_,b_,c_=jax.random.split(k,4); f=jax.vmap(front)(S); a=jax.random.categorical(a_,H[f]); S=many(jax.random.split(b_,P),S,a); hist=hist.at[:,t].set(jnp.stack([f,a],1).astype(jnp.int8)); alive=(S.player_health>0)
        w=alive.astype(jnp.float32)
        if RULE=='out+room': z=jax.vmap(look)(S); w=w/((z[:,None]==z[None])&alive[None]).sum(1).clip(1)
        w=jnp.where(alive.any(),w,1.); src=jax.random.categorical(c_,jnp.log(w+1e-12),shape=(P,)); now=(t+1)%R==0; src=jnp.where(now,src,jnp.arange(P)); S=jax.tree.map(lambda a:a[src],S); hist=hist[src]; return (S,hist,k),alive.mean()
    (S,hist,k),al=jax.lax.scan(go,(S,hist,k),jnp.arange(L)); did=jnp.zeros((KIND,A)).at[hist[:,:,0].astype(jnp.int32),hist[:,:,1].astype(jnp.int32)].add(1.); return hist[jax.random.randint(k,(),0,P),:K,1].astype(jnp.int32),did,al.min()
@jax.jit
def moment(k,s,H):
    k1,k2,k3=jax.random.split(k,3)
    if RULE=='dice': pl=jax.random.randint(k1,(B,K),0,A); did=jnp.zeros((KIND,A)); al=jnp.ones(B)
    else: pl,did,al=jax.lax.map(lambda q: dream(q[0],q[1],H),(jax.random.split(k1,B),s),batch_size=min(B,max(1,4096//P))); did=did.sum(0)
    def go(s,q): k,a=q; b=s; n=many(jax.random.split(k,B),s,a); return n,(n.player_health>0,n.player_drink>b.player_drink,n.player_food>b.player_food,n.is_sleeping)
    s,o=jax.lax.scan(go,s,(jax.random.split(k2,K),pl.T)); return s,o,pl,did,al
key=jax.random.PRNGKey(SEED); key,k=jax.random.split(key); s=jax.jit(jax.vmap(lambda k: env.reset(k,par)[1]))(jax.random.split(k,B)); H=jnp.zeros((KIND,A)); live=np.ones(B,bool); age=np.zeros(B,int); sip=np.zeros(B); meal=np.zeros(B); zz=np.zeros(B); t0=time.time(); n=0; mv=[]
while live.any() and n<LONG:
    key,k=jax.random.split(key); s,o,pl,did,al=moment(k,s,H); ok,dr,fo,sl=[np.asarray(v) for v in o]
    for i in range(K): live&=ok[i]; age+=live; sip+=dr[i]&live; meal+=fo[i]&live; zz+=sl[i]&live
    n+=K; mv.append(float(((np.asarray(pl)>0)&(np.asarray(pl)<5)).mean()))
    if HAB and RULE!='dice': p=jax.nn.softmax(H,1); c=did.sum(1,keepdims=True); q=jnp.where(c>50,did/c.clip(1),p); H=jnp.log((1-ETA)*p+ETA*q+1e-5)
    if n%200==0: print(f'   {n:5d} doings {time.time()-t0:5.0f}s: {live.sum()} of {B} living, sips {sip.mean():.1f} meals {meal.mean():.1f}, walks {np.mean(mv[-50:]):.2f}, darkest imagination {float(al.min()):.2f}',flush=True)
u=np.maximum(age,1); print(f'{RULE} habit {HAB}, {P} futures {L} deep, {B} bodies: a life {age.mean():.0f} +- {age.std()/B**.5:.0f} (middle {np.median(age):.0f}, longest {age.max()}, still living at {n}: {live.sum()}) | a life: sips {sip.mean():.1f} meals {meal.mean():.1f} asleep {zz.sum()/u.sum():.2f} | {time.time()-t0:.0f}s',flush=True)
if HAB and RULE!='dice':
    from craftax.craftax.constants import Action,BlockType; p=np.asarray(jax.nn.softmax(H,1)); nm={b.value:b.name for b in BlockType}; nm[KIND-1]='COW'; an={a.value:a.name for a in Action}
    for f in(2,3,5,KIND-1): print('      before',nm.get(f,f),':',', '.join(f'{an[i]} {p[f,i]:.2f}' for i in np.argsort(-p[f])[:5]))
