"""LAND=empties: a land has a herd of COWS and no more.  A cow that is eaten does not come back in that land ; one that strayed out of sight is not eaten and may be met again.  The fewer are left the seldomer one is met.  Water stays.  The rule reads the land and never her: not how old she is, not how well she does.
LAND=borrowed, the twin: a land that empties at the same pace by another's grazing: whenever the next body, in its own land, eats a cow, one is gone here.  What she eats herself comes back ; so her doing and the emptying have nothing to do with one another.
Only the cows of the land above are meant.  Below ground other beasts are born as before, that way out stays open, and the plants (600 doings to ripen).
python land.py       tries it, processor only: hunters that see everything, some keen, some lazy, never thirsty, tired or wounded, who die by lot"""
import jax,jax.numpy as jnp
def graze(k,b,n,less,H,own,far=14):      # one body: the world before and after one doing, how many cows its land has lost of H -> the world with the herd's law kept, how many were eaten just now
    up=(b.player_level==0)&(n.player_level==0); m,w=b.passive_mobs,n.passive_mobs; bp,wp=m.position[0],w.position[0]; same=m.mask[0]&w.mask[0]&(jnp.abs(bp-wp).sum(-1)<=1); gone=(m.mask[0]&~same&(jnp.abs(bp-n.player_position).sum(-1)<far)&up).sum()
    there=jnp.maximum(H-less-gone*own,0); new=w.mask[0]&~same&up; no=new&~((same.sum()<there)&(jax.random.uniform(jax.random.fold_in(k,77))<there/H)); return n.replace(passive_mobs=w.replace(mask=w.mask.at[0].set(w.mask[0]&~no)),mob_map=n.mob_map.at[0,wp[:,0],wp[:,1]].set(jnp.where(no,False,n.mob_map[0,wp[:,0],wp[:,1]]))),gone
def calm(n):      # BEASTS: a land without beasts that hurt: neither they nor what they shoot (cows and all else stay)
    mm=n.mob_map
    for w in('melee_mobs','ranged_mobs'): m=getattr(n,w); l=jnp.arange(m.mask.shape[0])[:,None]; mm=mm.at[l,m.position[...,0],m.position[...,1]].min(~m.mask)
    return n.replace(mob_map=mm,melee_mobs=n.melee_mobs.replace(mask=n.melee_mobs.mask&False),ranged_mobs=n.ranged_mobs.replace(mask=n.ranged_mobs.mask&False),mob_projectiles=n.mob_projectiles.replace(mask=n.mob_projectiles.mask&False))
def after(less,gone,d,own): return jnp.where(d,0,less+(gone if own else jnp.roll(gone,-1)))      # whoever is born gets a land with a whole herd
if __name__=='__main__':
    import os,sys,time,numpy as np; from craftax.craftax_env import make_craftax_env_from_name; env=make_craftax_env_from_name('Craftax-Symbolic-v1',auto_reset=False); par=env.default_params; N,H,T=64,6,int(sys.argv[1]) if len(sys.argv)>1 else 4000; print(jax.devices(),flush=True)
    def hunt(k,s,keen):      # towards the nearest cow, then strike it ; some are keen, some lazy
        m=s.passive_mobs; v=m.position[0]-s.player_position; d=jnp.where(m.mask[0],jnp.abs(v).sum(-1),999); v=v[d.argmin()]; go=jnp.where(jnp.abs(v[0])>jnp.abs(v[1]),jnp.where(v[0]<0,3,4),jnp.where(v[1]<0,1,2)); k1,k2,k3=jax.random.split(k,3); lot=jax.random.randint(k1,(),1,5); a=jnp.where((d.min()<999)&(jax.random.uniform(k2)<.8),go,lot); return jnp.where(jax.random.uniform(k3)<keen,jnp.where((d.min()==1)&(jax.random.uniform(k1)<.6),5,a),lot)
    key=jax.random.PRNGKey(1); pool=jax.jit(jax.vmap(lambda k: env.reset(k,par)[1]))(jax.random.split(key,256)); keen=jax.random.permutation(key,jnp.linspace(.05,1,N)); order=np.argsort(np.asarray(keen))
    for kind in ('','empties','borrowed'):
        @jax.jit
        def turn(key,s,land):
            def one(k,s,less,keen):
                a=hunt(jax.random.fold_in(k,5),s,keen); f=s.player_food; n=env.step(k,s,a,par)[1]; full=n.player_food>f; n=n.replace(player_health=9.,player_drink=9,player_energy=9,player_thirst=0.,player_fatigue=0.,is_sleeping=False); n,g=graze(k,s,n,less,H,kind=='empties') if kind else (n,0); return n.replace(player_food=jnp.minimum(n.player_food,3)),g,full
            n,g,full=jax.vmap(one)(jax.random.split(key,N),s,land,keen); d=jax.random.uniform(key,(N,))<1/1200; see=(n.timestep,g,jnp.maximum(H-land,0),full); land=after(land,g,d,kind=='empties'); to=jax.random.randint(key,(N,),0,256); return jax.tree.map(lambda a,b: jnp.where(d.reshape((-1,)+(1,)*(a.ndim-1)),b[to],a),n,pool),land,see      # an end by lot, then a newborn in another land
        s=jax.tree.map(lambda a:a[:N],pool); land=jnp.zeros(N,jnp.int32); t0=time.time(); R=[]
        for t in range(T): key,k=jax.random.split(key); s,land,see=turn(k,s,land); R.append([np.asarray(z) for z in see])
        A,E,L,F=[np.stack(z)[T//4:][:,order] for z in zip(*R)]; print(f'\n{kind or "as it was"} ({H} cows a land), {time.time()-t0:.0f} s | meals {F.sum()}, counted as eaten {E.sum()} | by age: meals per 1,000 doings of the lazy third, of the keen third ; cows left with the lazy, with the keen',flush=True)
        for lo,hi in ((0,250),(250,500),(500,1000),(1000,2000),(2000,4000)):
            m=(A>=lo)&(A<hi); z=[m[:,:N//3],m[:,-N//3:]]; f=[F[:,:N//3],F[:,-N//3:]]; l=[L[:,:N//3],L[:,-N//3:]]; print(f'  {lo:5d}-{hi:<5d}',' '.join(f'{1000*q[y].mean():6.1f}' if y.any() else '     -' for q,y in zip(f,z)),' ; ',' '.join(f'{q[y].mean():5.2f}' if y.any() else '    -' for q,y in zip(l,z)),flush=True)
