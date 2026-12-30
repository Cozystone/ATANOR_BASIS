"""How far does a habit without eyes get in the calm land?  Walks straight on, turns now and then, strikes so and so often ; and the same with one glance: strikes more when something other than ground is before the face.  Tells whether a sip and a meal lie within reach of variation by lot.  A ruler, not a part.
python blind.py [BODIES]     processor only"""
import os,sys,time; os.environ['BEASTS']='0'; N=int(sys.argv[1]) if len(sys.argv)>1 else 384
import jax,jax.numpy as jnp,numpy as np; from craftax.craftax_env import make_craftax_env_from_name; from craftax.craftax.constants import BlockType; from land import calm
env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; key=jax.random.PRNGKey(5); first=jax.jit(jax.vmap(lambda k: env.reset(k,par)[1]))(jax.random.split(key,N)); STEP=jnp.array([[0,0],[0,-1],[0,1],[-1,0],[1,0]]); T=900
@jax.jit
def run(key,strike,turn,doze,see,stay):
    def one(k,s,way,live,c,q):
        k1,k2,k3,k4,k5=jax.random.split(k,5); way=jnp.where(jax.random.uniform(k1)<turn,jax.random.randint(k2,(),1,5),way); f=jnp.clip(s.player_position+STEP[s.player_direction],0,47); cow=s.mob_map[s.player_level,f[0],f[1]]; water=s.map[s.player_level,f[0],f[1]]==BlockType.WATER.value; thing=cow|water
        do=jax.random.uniform(k3)<jnp.where((see>0)&thing,stay,strike); a=jnp.where(do,5,way); a=jnp.where((s.player_energy<9)&(jax.random.uniform(k4)<doze),6,a); fo,dr=s.player_food,s.player_drink; n=calm(env.step(k5,s,a,par)[1]); c=c+live*jnp.array([n.player_drink>dr,n.player_food>fo,s.is_sleeping]); return jax.tree.map(lambda p,q: jnp.where(live,p,q),n,s),way,live&(n.player_health>0),c,q
    return jax.lax.scan(lambda z,k: (jax.vmap(one)(jax.random.split(k,N),*z),None),(first,jnp.ones(N,int),jnp.ones(N,bool),jnp.zeros((N,3),int),jnp.zeros(N)),jax.random.split(key,T))[0]
print(N,'bodies, calm land, at most',T,'doings\nstrikes  turns  dozes  | life mean, 1 in 10 over | sips  meals a life | lives with a sip, with a meal',flush=True)
rows=[(see,strike,turn,.3) for see in (0,1) for strike in ((.1,.3,.5,.7,.9) if not see else (.1,)) for turn in (.05,.2,.6)] if len(sys.argv)<3 else [(0,s,t,d) for s in (.5,.65) for t in (.2,.4) for d in (.03,.1,1.)]
for see,strike,turn,doze in rows:
    t0=time.time(); s,_,l,c,_=run(key,strike,turn,doze,see,.9); a=np.asarray(s.timestep); c=np.asarray(c); print(f'{"with a glance " if see else ""}{strike:4.2f} {turn:6.2f} {doze:6.2f}  | {a.mean():5.0f} {np.percentile(a,90):5.0f} | {c[:,0].mean():5.2f} {c[:,1].mean():5.2f} | {(c[:,0]>0).mean():.2f} {(c[:,1]>0).mean():.2f}   ({time.time()-t0:.0f} s)',flush=True)
