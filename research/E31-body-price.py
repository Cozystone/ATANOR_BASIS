"""Price of the arm's world before any infant: how often does a newborn that only twitches touch a thing, and how much is there to be won? Five pushes a beat (turn one way, the other, lower, raise, nothing); a beat is a fifth of a second. One of three things is food for the whole life. A touch counts when it begins; the thing is put back once the hand has left it.
The two hands that know (sure: told the food; tries: finds it by touching) are rulers only, never shown to an infant."""
import mujoco, numpy as np, table as T, time, sys
from concurrent.futures import ThreadPoolExecutor
def life(a):
    seed, who, step = a; m, d = T.table(seed=seed % 8, eye=None); r = np.random.default_rng(seed); home = d.qpos.copy(); adr = [m.jnt_qposadr[m.body(f'thing{i}').jntadr[0]] for i in range(3)]; dof = [m.jnt_dofadr[m.body(f'thing{i}').jntadr[0]] for i in range(3)]
    at = [float(np.arctan2(home[q], -(home[q + 1] + .0452))) for q in adr]; food = int(r.integers(3)); goal = np.array([0., -1.8]); on = -1; got = [0, 0]; first = 0; bad = set(); known = food if who == 'sure' else None; pick = known; far = []; sign = [0, 0]; lift = 0
    for b in range(64):
        if who == 'twitch': k = int(r.integers(5))
        else:
            if pick is None: pick = int(r.choice([i for i in range(3) if i not in bad]))
            e = at[pick] - goal[0]; k = 3 if lift else ((1 if e > 0 else 0) if abs(e) > step / 2 + .01 else 2); lift = max(0, lift - 1)
        goal += [(-step, 0), (step, 0), (0, step), (0, -step), (0, 0)][k]; goal = np.clip(goal, [-1.2, -2.2], [1.2, -1.1]); hit = -1; c0 = d.ctrl.copy()
        for s in range(10): d.ctrl[:] = c0 + (goal - c0) * min(1, (s + 1) / 7); mujoco.mj_step(m, d, 5); hit = max(hit, T.touched(m, d))
        if hit >= 0 and hit != on:
            ok = hit == food; got[ok] += 1; first = first or b + 1
            if who == 'tries': (bad.add(hit) if not ok else None); pick = hit if ok else None
            lift = 2
        if on >= 0 and hit != on: far.append(float(np.hypot(*(d.qpos[adr[on]:adr[on] + 2] - home[adr[on]:adr[on] + 2])))); d.qpos[adr[on]:adr[on] + 7] = home[adr[on]:adr[on] + 7]; d.qvel[dof[on]:dof[on] + 6] = 0; mujoco.mj_forward(m, d)
        on = hit
    return got[1], got[0], first, np.mean(far) if far else np.nan
if __name__ == '__main__':
    t = time.time(); n = 48
    with ThreadPoolExecutor(5) as P:
        for step in (.2, .3):
            for who in ('twitch', 'tries', 'sure'):
                z = np.array(list(P.map(life, [(i, who, step) for i in range(n)])), float); print(f'push {step} {who:7s} food {z[:, 0].mean():5.1f} other {z[:, 1].mean():5.1f} a life | lives that touched nothing {(z[:, 2] == 0).mean():.2f} | first touch at beat {z[z[:, 2] > 0, 2].mean():.0f} | pushed away {np.nanmean(z[:, 3]) * 100:.1f} cm | {time.time() - t:.0f} s', flush=True)
