"""Thousands of arms living at once in the simulator's own physics (gate 8, second piece; 12-24). One of three things is food for the whole life; how each looks is drawn anew for every life. Five pushes a beat: turn one way, the other, lower, raise, nothing. A beat is a fifth of a second.
The infant is told: how full it is, its own two joint angles, whether its hand is touching something, what it just gained or lost. NOT told: where things are, which one it touched, which is food.
stronger: how far one push goes, drawn for every life (.8-1.2 in rearing).      python world.py: check against price.py, and speed"""
import mujoco, numpy as np, torch, table as T
from mujoco import rollout
STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS; STEP, SUB, RAMP = .3, 50, 35; LO, HI = np.array([-1.2, -2.2]), np.array([1.2, -1.1])
def model():
    made = mujoco.MjSpec.compile
    def compile_(s, *a):      # one touch sense for each thing: is any part of the arm on it
        for i in range(3):
            q = s.add_sensor(); q.name = f'on{i}'; q.type = mujoco.mjtSensor.mjSENS_CONTACT; q.objtype, q.objname = mujoco.mjtObj.mjOBJ_BODY, f'thing{i}'; q.reftype, q.refname = mujoco.mjtObj.mjOBJ_XBODY, 'Base'; q.intprm[:3] = [1, 0, 1]
        return made(s, *a)
    mujoco.MjSpec.compile = compile_
    try: return T.table(eye=None)
    finally: mujoco.MjSpec.compile = made
class World:
    def __init__(s, n, seed=0, strong=(.8, 1.2), flip=False, threads=8, drain=.03, gain=.25, hurt=.1, move=False):      # move: once the hand has left a touched thing, that thing and one of the other two (by lot) change places, so where it was no longer tells where it is
        s.move = move
        s.n, s.r = n, np.random.default_rng(seed); s.m, d = model(); s.d = [mujoco.MjData(s.m) for _ in range(threads)]; s.pool = rollout.Rollout(nthread=threads); z = np.zeros(mujoco.mj_stateSize(s.m, STATE)); mujoco.mj_getState(s.m, d, z, STATE); s.z = np.repeat(z[None], n, 0)
        at = np.linspace(-.8, .8, 3) + s.r.uniform(-.12, .12, (n, 3)); s.q = np.array([1 + s.m.jnt_qposadr[s.m.body(f'thing{i}').jntadr[0]] for i in range(3)]); s.v = np.array([1 + s.m.nq + s.m.jnt_dofadr[s.m.body(f'thing{i}').jntadr[0]] for i in range(3)]); s.a = [1 + s.m.joint(j).qposadr[0] for j in T.FREE]; s.at = at
        for i in range(3): s.z[:, s.q[i]] = .27 * np.sin(at[:, i]); s.z[:, s.q[i] + 1] = -.0452 - .27 * np.cos(at[:, i])
        s.home = s.z.copy(); s.goal = np.repeat([[0., -1.8]], n, 0); s.food = s.r.integers(0, 3, n); s.strong = s.r.uniform(*strong, n); s.way = s.r.choice([-1., 1.], (n, 2)) if flip else np.ones((n, 2)); s.on = np.full(n, -1); s.store = np.full(n, .6); s.alive = np.ones(n, bool); s.drain, s.gain, s.hurt = drain, gain, hurt
    def step(s, a):
        """a n (0 turn one way, 1 the other, 2 lower, 3 raise, 4 nothing) -> felt change of fullness n, thing newly touched n (-1 none)"""
        a = np.asarray(a); go = np.zeros((s.n, 2)); go[a == 0, 0] = -1; go[a == 1, 0] = 1; go[a == 2, 1] = 1; go[a == 3, 1] = -1; c0 = s.goal.copy(); s.goal = np.clip(s.goal + go * s.way * (STEP * s.strong)[:, None], LO, HI)
        w = np.minimum(1, np.arange(1, SUB + 1) / RAMP)[None, :, None]; z, on = s.pool.rollout(s.m, s.d, s.z, c0[:, None] + (s.goal - c0)[:, None] * w); s.z = z[:, -1].copy(); t = (on > 0).any(1); hit = np.where(t.any(1), t.argmax(1), -1); k = np.where((s.on >= 0) & (hit != s.on))[0]; o = s.on[k]
        for j in range(7): s.z[k, s.q[o] + j] = s.home[k, s.q[o] + j]
        for j in range(6): s.z[k, s.v[o] + j] = 0
        if s.move and len(k):
            u = (o + s.r.integers(1, 3, len(k))) % 3
            for j in (0, 1): x = s.home[k, s.q[o] + j].copy(); s.home[k, s.q[o] + j] = s.home[k, s.q[u] + j]; s.home[k, s.q[u] + j] = x
            x = s.at[k, o].copy(); s.at[k, o] = s.at[k, u]; s.at[k, u] = x
            for t_ in (o, u):
                for j in range(7): s.z[k, s.q[t_] + j] = s.home[k, s.q[t_] + j]
                for j in range(6): s.z[k, s.v[t_] + j] = 0
        new = (hit >= 0) & (hit != s.on) & s.alive; was = s.store.copy(); s.store = np.clip(s.store - s.drain + new * np.where(hit == s.food, s.gain, -s.hurt), 0, 1) * s.alive; s.on = hit; s.alive &= s.store > 0; return s.store - was, np.where(new, hit, -1)
    def arm(s): return s.z[:, s.a]
    def things(s): return np.stack([s.z[:, s.q[i]:s.q[i] + 3] for i in range(3)], 1)
if __name__ == '__main__':
    import time; n = 1024
    for who in ('twitch', 'tries'):
        w = World(n, 5, strong=(1, 1), drain=0, hurt=0); r = np.random.default_rng(1); got = np.zeros((n, 2)); bad = np.zeros((n, 3), bool); pick = np.full(n, -1); lift = np.zeros(n, int); i = np.arange(n); t = time.time(); low = []
        for b in range(64):
            if who == 'twitch': a = r.integers(0, 5, n)
            else: q = np.where(pick < 0, (r.random((n, 3)) - bad * 9).argmax(1), pick); pick = q; e = w.at[i, q] - w.goal[:, 0]; a = np.where(lift > 0, 3, np.where(np.abs(e) > .16, (e > 0).astype(int), 2)); lift = np.maximum(0, lift - 1)
            _, hit = w.step(a); h = hit >= 0; ok = h & (hit == w.food); got[ok, 1] += 1; got[h & ~ok, 0] += 1; lift[h] = 2; bad[i[h & ~ok], hit[h & ~ok]] = True; pick[h & ~ok] = -1; low.append(np.abs(w.z).max())
        print(f'{who}: food {got[:, 1].mean():.1f} other {got[:, 0].mean():.1f} a life | touched nothing {(got.sum(1) == 0).mean():.2f} | 64 beats of {n} lives {time.time() - t:.1f} s | wildest number {max(low):.1f}, broken {np.isnan(w.z).any()}', flush=True)
