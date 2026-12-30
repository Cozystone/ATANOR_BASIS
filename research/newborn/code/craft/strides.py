"""A RULER, NOT THE CHILD (na 06:18, 4a: "do not dream doings, dream STRIDES").  A future is a chain of WISHES: one of the kinds of thing in sight, drawn by lot, and how long to stay at it ; a hand that is GIVEN here (it walks to the nearest of that kind and touches it) carries it out.  DEEP doings are dreamt ; the futures that go out are gone, their empty seats are filled by copies of living ones ; one of the living, drawn evenly, says the next wishes.  No points, no list of what is good, no habit.
 RULE  lot    wishes by lot, no imagination (the hand is the same): what the hand alone is worth
       out    as above
       swap   as out, but all this body has NOT SEEN is dreamt from another land: the ceiling of a child whose imagination is true for what it knows
       blindout  as many seats are emptied, but by lot: choosing cut, all else the same
python strides.py RULE BODIES FUTURES DEEP LONGEST SEED"""
import os,sys,time; os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.25'); import numpy as np,jax,jax.numpy as jnp; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import land as G; from craftax.craftax_env import make_craftax_env_from_name; from craftax.craftax.constants import SOLID_BLOCKS,BlockType,Action
RULE=sys.argv[1]; B,P,L,LONG,SEED=[int(v) for v in sys.argv[2:7]]; K=10; env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; KIND=40; COW,LIE=KIND-1,KIND; SOLID=jnp.zeros(KIND+1,bool).at[jnp.array(SOLID_BLOCKS)].set(True); SOLID=SOLID.at[COW].set(True); DIR=jnp.array([[0,-1],[0,1],[-1,0],[1,0]]); DY,DX=jnp.meshgrid(jnp.arange(-4,5),jnp.arange(-5,6),indexing='ij'); DIST=jnp.abs(DY)+jnp.abs(DX)
one=lambda k,s,a: G.calm(env.step(k,s,a,par)[1])
def sight(s):      # what lies round her, by kind (named, as in the ruler of 06:12: the rival is the habit with one glance, 536 to 557)
    l=s.player_level; y,x=s.player_position[0]+DY,s.player_position[1]+DX; ins=(y>=0)&(y<48)&(x>=0)&(x<48); w=jnp.where(ins,s.map[l,y.clip(0,47),x.clip(0,47)],0).clip(0,KIND-2); m=s.passive_mobs; r=m.position[l]-s.player_position+jnp.array([4,5]); ok=m.mask[l]&(r[:,0]>=0)&(r[:,0]<9)&(r[:,1]>=0)&(r[:,1]<11); return w.at[jnp.where(ok,r[:,0],99),jnp.where(ok,r[:,1],99)].set(COW,mode='drop')
def wish(k,w):      # one of the kinds in sight, or to lie down ; and for how long
    a,b=jax.random.split(k); there=jnp.zeros(KIND+1).at[jnp.where(DIST>0,w,0)].set(1.).at[0].set(0.).at[LIE].set(1.); return jax.random.categorical(a,jnp.log(there+1e-9)),jax.random.randint(b,(),1,13)
def hand(k,s,w,g):      # the given hand
    hit=(w==g)&(DIST>0); d=jnp.where(hit,DIST,99); i=jnp.argmin(d); ty,tx=DY.flatten()[i],DX.flatten()[i]; seen=hit.any(); nb=w[4+DIR[:,0],5+DIR[:,1]]; f=DIR[s.player_direction-1]; before=w[4+f[0],5+f[1]]
    c=jnp.abs(ty-DIR[:,0])+jnp.abs(tx-DIR[:,1])+jnp.where(SOLID[nb]&(nb!=g),50,0)+2.*jax.random.uniform(k,(4,)); mv=jnp.argmin(jnp.where(seen,c,jax.random.uniform(k,(4,))+jnp.where(SOLID[nb],50,0)))+1; at=before==g; return jnp.where(g==LIE,Action.SLEEP.value,jnp.where(at,Action.DO.value,mv)),at|(g==LIE),seen|(g==LIE)
def act(k,s,g,left,go):      # one doing toward the wish ; a new wish when it has stayed long enough, has lost it, or has walked too long
    k1,k2,k3,k4=jax.random.split(k,4); w=sight(s); g2,l2=wish(k1,w); new=(left<=0)|(go>25); g,left,go=jnp.where(new,g2,g),jnp.where(new,l2,left),jnp.where(new,0,go); a,at,seen=hand(k2,s,w,g); s=one(k3,s,a); return s,g,jnp.where(seen,left-at,0),go+1
def dream(k,s,g,left,go,other,seen):
    if RULE=='swap':      # 06:55: until then the cows' true places leaked into the dream (first swap run); now a cow is known only while it is in sight, the rest are the other land's
        c,o=s.passive_mobs,other.passive_mobs; near=lambda q: (jnp.abs(q[...,0]-s.player_position[0])<=4)&(jnp.abs(q[...,1]-s.player_position[1])<=5); mine=near(c.position); lev=jnp.arange(c.mask.shape[0])[:,None]
        c=jax.tree.map(lambda a,b: jnp.where(mine.reshape(mine.shape+(1,)*(a.ndim-2)),a,b),c,o); c=c.replace(mask=jnp.where(mine,c.mask,c.mask&~near(c.position))); mm=(s.mob_map&False).at[lev,c.position[...,0],c.position[...,1]].max(c.mask)
        s=s.replace(map=jnp.where(seen,s.map,other.map),item_map=jnp.where(seen,s.item_map,other.item_map),passive_mobs=c,mob_map=mm)
    S=jax.tree.map(lambda a: jnp.broadcast_to(a,(P,)+a.shape),s); keep=jax.random.uniform(k,(P,))<.5; g,left,go=[jnp.broadcast_to(v,(P,)) for v in(g,left,go)]; left=jnp.where(keep,left,0); first=jnp.zeros((P,3),jnp.int32)
    def step(c,t):
        S,g,left,go,first,k=c; k,a_,b_=jax.random.split(k,3); S,g,left,go=jax.vmap(act)(jax.random.split(a_,P),S,g,left,go); first=jnp.where(t==0,jnp.stack([g,left,go],1),first); alive=S.player_health>0; empty=~alive&alive.any()
        def fill(q):
            S,g,left,go,first=q; seats=empty if RULE!='blindout' else (lambda u: jnp.argsort(jnp.argsort(u))<empty.sum())(jax.random.uniform(b_,(P,))); w=jnp.where(RULE=='blindout',jnp.zeros(P),jnp.where(alive,0.,-1e9)); src=jnp.where(seats,jax.random.categorical(a_,w,shape=(P,)),jnp.arange(P)); return jax.tree.map(lambda a:a[src],(S,g,left,go,first))
        q=jax.lax.cond((t+1)%10==0,fill,lambda q:q,(S,g,left,go,first)); return q+(k,),alive.mean()
    (S,g,left,go,first,k),al=jax.lax.scan(step,(S,g,left,go,first,k),jnp.arange(L)); alive=(S.player_health>0) if RULE!='blindout' else jnp.ones(P,bool); w=jnp.where(alive.any(),jnp.where(alive,0.,-1e9),0.); return first[jax.random.categorical(k,w)],al.min()
def mark(seen,s): y,x=s.player_position[0]+DY,s.player_position[1]+DX; ok=(y>=0)&(y<48)&(x>=0)&(x<48); return seen.at[s.player_level,jnp.where(ok,y,99),jnp.where(ok,x,99)].set(True,mode='drop')
@jax.jit
def moment(k,s,g,left,go,other,seen):
    k1,k2=jax.random.split(k); al=jnp.ones(B)
    if RULE!='lot': f,al=jax.vmap(dream)(jax.random.split(k1,B),s,g,left,go,other,seen); g,left,go=f[:,0],f[:,1],f[:,2]
    def step(c,k): s,g,left,go,seen=c; b=s; s,g,left,go=jax.vmap(act)(jax.random.split(k,B),s,g,left,go); seen=jax.vmap(mark)(seen,s); return (s,g,left,go,seen),(s.player_health>0,s.player_drink>b.player_drink,s.player_food>b.player_food,s.is_sleeping,g)
    c,o=jax.lax.scan(step,(s,g,left,go,seen),jax.random.split(k2,K)); return c,o,al
key=jax.random.PRNGKey(SEED); key,k,q=jax.random.split(key,3); born=jax.jit(jax.vmap(lambda k: env.reset(k,par)[1])); s=born(jax.random.split(k,B)); other=born(jax.random.split(q,B)); g,left,go=[jnp.zeros(B,jnp.int32)]*3; seen=jax.vmap(mark)(jnp.zeros((B,)+s.map.shape[1:],bool),s); live=np.ones(B,bool); age,sip,meal,zz=[np.zeros(B) for _ in range(4)]; t0=time.time(); n=0; wants=np.zeros(KIND+1); dark=[]
while live.any() and n<LONG:
    key,k,q=jax.random.split(key,3)
    if RULE=='swap' and n%100==0: other=born(jax.random.split(q,B))
    (s,g,left,go,seen),o,al=moment(k,s,g,left,go,other,seen); ok,dr,fo,sl,gg=[np.asarray(v) for v in o]; dark.append(float(np.asarray(al)[live].min()))
    for i in range(K): live&=ok[i]; age+=live; sip+=dr[i]&live; meal+=fo[i]&live; zz+=sl[i]&live; wants+=np.bincount(gg[i][live],minlength=KIND+1)
    n+=K
    if n%200==0: print(f'   {n:5d} doings {time.time()-t0:5.0f}s: {live.sum()} of {B} living, sips {sip.mean():.1f} meals {meal.mean():.1f}, fewest dreams left {min(dark[-20:]):.2f}',flush=True)
nm={b.value:b.name for b in BlockType}; nm[COW],nm[LIE]='COW','LIE DOWN'; u=max(age.sum(),1)
print(f'{RULE}, {P} futures {L} deep, {B} bodies: a life {age.mean():.0f} +- {age.std()/B**.5:.0f} (middle {np.median(age):.0f}, shortest {age.min():.0f}, longest {age.max():.0f}, still living at {n}: {live.sum()}) | a life: sips {sip.mean():.1f} meals {meal.mean():.1f} asleep {zz.sum()/u:.2f} | wishes '+' '.join(f'{nm.get(i,i)} {wants[i]/wants.sum():.2f}' for i in np.argsort(-wants)[:7])+f' | {time.time()-t0:.0f}s',flush=True)
