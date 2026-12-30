"""What is each want worth, in doings lived, if the hand could do it?  A ruler, never a part of her: it reads the world's own numbers.  Only what stands in the picture (9 by 11) counts as seen ; if nothing wished is in sight it walks on, mostly straight.
python worth.py [BODIES] [DOINGS]      processor only ; env BEASTS=0: the same land without beasts that hurt"""
import os,sys,time,jax,jax.numpy as jnp,numpy as np; from craftax.craftax_env import make_craftax_env_from_name; from craftax.craftax.constants import BlockType
env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; N=int(sys.argv[1]) if len(sys.argv)>1 else 256; T=int(sys.argv[2]) if len(sys.argv)>2 else 1500
key=jax.random.PRNGKey(3); first=jax.jit(jax.vmap(lambda k: env.reset(k,par)[1]))(jax.random.split(key,N)); Y,X=jnp.meshgrid(jnp.arange(48),jnp.arange(48),indexing='ij'); STEP=jnp.array([[0,0],[0,-1],[0,1],[-1,0],[1,0]])
BEASTS=int(os.environ.get('BEASTS',1))
def calm(n):      # no beast that hurts: neither they nor what they shoot
    mm=n.mob_map
    for w in('melee_mobs','ranged_mobs'): m=getattr(n,w); l=jnp.arange(m.mask.shape[0])[:,None]; mm=mm.at[l,m.position[...,0],m.position[...,1]].min(~m.mask)
    return n.replace(mob_map=mm,melee_mobs=n.melee_mobs.replace(mask=n.melee_mobs.mask&False),ranged_mobs=n.ranged_mobs.replace(mask=n.ranged_mobs.mask&False),mob_projectiles=n.mob_projectiles.replace(mask=n.mob_projectiles.mask&False))
def near(s,m): v=jnp.stack([Y-s.player_position[0],X-s.player_position[1]],-1); d=jnp.where(m&(jnp.abs(v[...,0])<=4)&(jnp.abs(v[...,1])<=5),jnp.abs(v).sum(-1),999).reshape(-1); i=d.argmin(); return d[i],v.reshape(-1,2)[i]
def beasts(s,w): m=getattr(s,w); v=m.position[s.player_level]-s.player_position; d=jnp.where(m.mask[s.player_level]&(jnp.abs(v[:,0])<=4)&(jnp.abs(v[:,1])<=5),jnp.abs(v).sum(-1),999); i=d.argmin(); return d[i],v[i]
def reach(k,s,d,v):      # one step towards it, or do, once it is before the face
    k1,k2=jax.random.split(k); a=jnp.where(v[0]<0,3,4); b=jnp.where(v[1]<0,1,2); go=jnp.where((v[1]==0)|((v[0]!=0)&(jax.random.uniform(k1)<.5)),a,b); go=jnp.where((jax.random.uniform(k2)<.15)&(d>1),jax.random.randint(k1,(),1,5),go); return jnp.where((d==1)&(s.player_direction==go),5,go)
def hand(k,s,way,W):
    k0,k1,k2,k3=jax.random.split(k,4); way=jnp.where(jax.random.uniform(k0)<.08,jax.random.randint(k1,(),1,5),way); front=s.player_position+STEP[way]; far=way
    a=far if 'walk' in W else jnp.where('dice' in W,jax.random.randint(k3,(),0,43),0)
    if 'cow' in W: d,v=beasts(s,'passive_mobs'); want=s.player_food<7; a=jnp.where(want,jnp.where(d<99,reach(k2,s,d,v),far),a)
    if 'water' in W: d,v=near(s,s.map[s.player_level]==BlockType.WATER.value); want=(s.player_drink<7)&(('cow' not in W)|(s.player_drink<=s.player_food)|(d<3)); a=jnp.where(want,jnp.where(d<99,reach(k2,s,d,v),far),a)
    if 'sleep' in W: a=jnp.where((s.player_energy<4)&(jnp.minimum(s.player_food,s.player_drink)>3),6,a)
    if 'doze' in W: a=jnp.where((s.player_energy<9)&((not {'water','cow'}&set(W))|(jnp.minimum(s.player_food if 'cow' in W else 9,s.player_drink if 'water' in W else 9)>=7)),6,a)      # sleeps whenever it can
    if 'strike' in W: d,v=beasts(s,'melee_mobs'); a=jnp.where(d<=2,reach(k2,s,d,v),a)
    if 'flee' in W: d,v=beasts(s,'melee_mobs'); a=jnp.where(d<=3,jnp.where(jnp.abs(v[0])>=jnp.abs(v[1]),jnp.where(v[0]>0,3,4),jnp.where(v[1]>0,1,2)),a)
    return a,way
print('beasts' if BEASTS else 'NO beasts',f'{N} bodies, one life each, at most {T} doings\n{"wants":28s} middle life | mean | a quarter lives past | still alive | of the dead: struck by a beast in the last 30 doings | sips, meals a life',flush=True)
for W in ('dice','still','still doze','walk','walk doze','walk water','walk water doze','walk water cow','walk water cow doze') if os.environ.get('DOZE') else ('dice','still','walk','walk water','walk cow','walk strike','walk flee','walk water strike','walk water cow','walk water cow strike','walk water cow sleep','walk water cow sleep strike','walk water cow sleep flee'):
    if not BEASTS and ('strike' in W or 'flee' in W): continue
    @jax.jit
    def run(key):
        def one(k,s,way,live,hit,c):
            ka,kb=jax.random.split(k); a,way=hand(ka,s,way,W.split()); f,w,h=s.player_food,s.player_drink,s.player_health; n=env.step(kb,s,a,par)[1]; n=n if BEASTS else calm(n); hit=jnp.where(live&(n.player_health<h-1.5),n.timestep,hit); c=c+live*jnp.array([n.player_drink>w,n.player_food>f]); n=jax.tree.map(lambda p,q: jnp.where(live,p,q),n,s); return n,way,live&(n.player_health>0),hit,c
        def turn(z,k): return jax.vmap(one)(jax.random.split(k,N),*z),None
        return jax.lax.scan(turn,(first,jnp.ones(N,int),jnp.ones(N,bool),jnp.full(N,-99),jnp.zeros((N,2),int)),jax.random.split(key,T))[0]
    if W=='dice': bar=0
    t0=time.time(); s,_,live,hit,c=run(key); a=np.asarray(s.timestep); l=np.asarray(live); h=np.asarray(hit); b=(a-h<=30)&~l; bar=bar or np.percentile(a,80); print(f'older than 4 in 5 of the dice {(a>bar).mean():.2f} | {W:28s} {np.median(a):6.0f} | {a.mean():6.0f} | {np.percentile(a,75):6.0f} | {l.mean():.2f} | {b.sum()/max(1,(~l).sum()):.2f} | '+' '.join(f'{x:.2f}' for x in np.asarray(c).mean(0))+f'   ({time.time()-t0:.0f} s)',flush=True)
