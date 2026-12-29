"""seat maker, 12-30, wall 4: the child's four acts and a two-armed body at a table.  The body is a company's (ALOHA 2, two ViperX arms, from google-deepmind/mujoco_menagerie), unchanged in shape and strength; of each arm waist, shoulder and elbow are free, the wrist is held bent down, the fingers shut.
GIVEN by us: the table, the eye over it, which joints are free, how long one stretch lasts (.6 s), back to rest after it, and that a thing is what differs from the empty table.
NOT given: where in the picture means which posture.  That the body finds out by flailing: what it touched was seen THERE, and its arms were SO."""
import mujoco, numpy as np, time, cv2
from mujoco import rollout
HOME = 'D:/ATANOR-experiments/robot_models/menagerie_two_arms/aloha/scene.xml'; STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
H, W = 200, 320; HALF = .026; REST = np.array([0., -1.2, 1.2]); BEND = .9; SUB, STAY = 250, 60      # 250 steps of 2 ms to get there, 60 more to rest on it
LO, HI = np.array([-.75, -.9, -.5]), np.array([.75, .7, 1.2])      # how far each free joint is flung when flailing
AREA = np.array([[-.24, .24], [-.17, .17]])      # where on the table things are put (metres, from its middle)
def model(tex=48, cloth=False):
    s = mujoco.MjSpec.from_file(HOME); w = s.worldbody
    for i in range(3):
        t = s.add_texture(name=f'skin{i}', type=mujoco.mjtTexture.mjTEXTURE_CUBE, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[.5, .5, .5], rgb2=[.5, .5, .5], width=tex, height=tex * 6); mt = s.add_material(name=f'skin{i}'); mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f'skin{i}'; mt.specular = 0; mt.shininess = 0
        b = w.add_body(name=f'thing{i}', pos=[-.15 + .15 * i, 0, HALF]); b.add_freejoint(); b.add_geom(name=f'thing{i}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[HALF] * 3, material=f'skin{i}', mass=.05, friction=[1, .02, .002])
        for a in ('left', 'right'):
            q = s.add_sensor(name=f'{a}{i}', type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=f'{a}/base_link', reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=f'thing{i}'); q.intprm = [1, 0, 1]
    if cloth: t = s.add_texture(name='cloth', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[.5, .5, .5], rgb2=[.5, .5, .5], width=160, height=100); mt = s.add_material(name='cloth'); mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'cloth'; mt.specular = 0; mt.shininess = 0; w.add_geom(name='cloth', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.56, .34, .0006], pos=[0, 0, .0003], material='cloth', contype=0, conaffinity=0)      # laid over the table; nothing feels it
    c = w.add_camera(name='head', pos=[0, -.42, .62], fovy=42); f = np.array([0, .02, 0.]) - c.pos; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x); c.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES; c.alt.xyaxes = [*x, *np.cross(-f, x)]
    s.visual.headlight.diffuse[:] = .35; s.visual.headlight.ambient[:] = .35; s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    for l in s.lights: l.diffuse = [.22, .22, .22]
    return s.compile()
class Arms:
    def __init__(s, n, seed=0, threads=8, cloth=False):
        s.n, s.r, s.m = n, np.random.default_rng(seed), model(cloth=cloth); s.d = [mujoco.MjData(s.m) for _ in range(threads)]; s.pool = rollout.Rollout(nthread=threads); d = mujoco.MjData(s.m); m = s.m
        J = [[m.joint(f'{a}/{j}').qposadr[0] for j in ('waist', 'shoulder', 'elbow')] for a in ('left', 'right')]; U = [[m.actuator(f'{a}/{j}').id for j in ('waist', 'shoulder', 'elbow')] for a in ('left', 'right')]; s.J, s.U = np.array(J), np.array(U)
        s.c0 = m.key_ctrl[0].copy(); s.c0[s.U] = REST
        for a in ('left', 'right'): s.c0[m.actuator(f'{a}/wrist_angle').id] = BEND; s.c0[m.actuator(f'{a}/gripper').id] = .002
        d.qpos[:16] = m.key_qpos[0][:16]; d.ctrl[:] = s.c0; s.q = np.array([m.jnt_qposadr[m.body(f'thing{i}').jntadr[0]] for i in range(3)])
        for i in range(3): d.qpos[s.q[i]:s.q[i] + 3] = [.0 + .1 * i, 3., HALF]
        for _ in range(1500): mujoco.mj_step(m, d)
        for i in range(3): d.qpos[s.q[i]:s.q[i] + 7] = [5. + i, 0, -.7, 1, 0, 0, 0]
        d.qvel[:] = 0; d.time = 0; mujoco.mj_forward(m, d); z = np.zeros(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, z, STATE); s.z0 = z; s.see_ = mujoco.Renderer(m, H, W); s.show = mujoco.MjData(m); s.tex = [m.texture(f'skin{i}').id for i in range(3)]; s.bare = s.picture(np.full((3, 3), np.nan)).astype(np.int16)
    def places(s, k):      # k tables: three places each, no two nearer than 9.5 cm
        p = AREA[:, 0] + s.r.random((k, 3, 2)) * (AREA[:, 1] - AREA[:, 0]); bad = np.arange(k)
        while len(bad): d = np.linalg.norm(p[bad][:, [0, 0, 1]] - p[bad][:, [1, 2, 2]], axis=2).min(1); bad = bad[d < .095]; p[bad] = AREA[:, 0] + s.r.random((len(bad), 3, 2)) * (AREA[:, 1] - AREA[:, 0])
        return np.concatenate([p, s.r.uniform(-.5, .5, (k, 3, 1))], 2)
    def state(s, p):      # p: 3 x (x, y, turn); nan = not on the table
        z = s.z0.copy()
        for i in range(3):
            if not np.isnan(p[i, 0]): z[1 + s.q[i]:1 + s.q[i] + 7] = [p[i, 0], p[i, 1], HALF, np.cos(p[i, 2] / 2), 0, 0, np.sin(p[i, 2] / 2)]
        return z
    def lay(s, x):      # another cloth on the table (100 x 160 x 3)
        i = s.m.texture('cloth').id; a = s.m.tex_adr[i]; s.m.tex_data[a:a + x.size] = x.reshape(-1); s.see_._gl_context.make_current(); mujoco.mjr_uploadTexture(s.m, s.see_._mjr_context, i)
    def picture(s, p, skins=None, z=None):
        mujoco.mj_setState(s.m, s.show, s.state(p) if z is None else z, STATE); mujoco.mj_forward(s.m, s.show)
        if skins is not None:
            for i, x in enumerate(skins):
                a = s.m.tex_adr[s.tex[i]]; w = s.m.tex_width[s.tex[i]]; x = cv2.resize(x, (w, w), interpolation=cv2.INTER_LINEAR); s.m.tex_data[a:a + 6 * w * w * 3] = np.tile(x.reshape(1, -1), (6, 1)).reshape(-1); s.see_._gl_context.make_current(); mujoco.mjr_uploadTexture(s.m, s.see_._mjr_context, s.tex[i])
        s.see_.update_scene(s.show, 'head'); return s.see_.render().copy()
    def stretch(s, p, arm, goal, after=False):
        """n tables; arm n (0 left, 1 right, -1 none), goal n x 3 -> the thing first touched (-1 none), and what the arm was told at that moment (after: and how things lie when the arm is back)"""
        n = len(p); z = np.stack([s.state(x) for x in p]); go = np.repeat(s.c0[None], n, 0); i = np.where(arm >= 0)[0]; go[i[:, None], s.U[arm[i]]] = goal[i]; w = np.minimum(1, np.arange(1, SUB + STAY + 1) / SUB)[None, :, None]; c = s.c0 + (go - s.c0)[:, None] * w; st, on = s.pool.rollout(s.m, s.d, z, c); t = on.reshape(n, SUB + STAY, 3, 2) > 0; t = t[np.arange(n), :, :, np.maximum(arm, 0)]; any_ = t.any((1, 2)) & (arm >= 0); at = t.any(2).argmax(1); hit = np.where(any_, t[np.arange(n), at].argmax(1), -1); told = c[np.arange(n), at][np.arange(n)[:, None], s.U[np.maximum(arm, 0)]]
        if not after: return hit, told
        end = np.repeat(s.z0[None], n, 0)
        for i in range(3): end[:, 1 + s.q[i]:8 + s.q[i]] = st.reshape(n, SUB + STAY, -1)[:, -1, 1 + s.q[i]:8 + s.q[i]]
        return hit, told, end
def things(pic, bare, most=3):
    """what differs from the empty table: at most three patches, left to right -> boxes (x0 y0 x1 y1)"""
    d = np.abs(pic.astype(np.int16) - bare).max(2); on = cv2.morphologyEx((d > 26).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8); st = st[1:]; st = st[st[:, 4] >= 60]; st = st[np.argsort(-st[:, 4])][:most]; st = st[np.argsort(st[:, 0] + st[:, 2] / 2)]; return np.stack([st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]], 1)
if __name__ == '__main__':
    t = time.time(); a = Arms(64, 1); print('built', round(time.time() - t, 1), 's'); E = 'WORK/maker/eye/'; P = np.load(E + 'e2_pic.npy', mmap_mode='r'); out = []
    for k in range(6):
        p = a.places(1)[0]; pic = a.picture(p, [P[k * 7, j, 5] for j in range(3)]); b = things(pic, a.bare); x = pic.copy()
        for q in b: cv2.rectangle(x, tuple(int(v) for v in q[:2]), tuple(int(v) for v in q[2:]), (255, 0, 0), 1)
        out.append(x)
    t = time.time(); [a.picture(p, [P[k, j, 5] for j in range(3)]) for k in range(50)]; print('ms a picture with new skins', round((time.time() - t) / 50 * 1000, 2)); cv2.imwrite('arms.png', cv2.resize(np.vstack([np.hstack(out[:3]), np.hstack(out[3:])]), None, fx=1.5, fy=1.5)[..., ::-1])
    p = a.places(512); arm = a.r.integers(0, 2, 512); goal = LO + a.r.random((512, 3)) * (HI - LO); t = time.time(); hit, at = a.stretch(p, arm, goal); print('512 flails', round(time.time() - t, 1), 's; touched a thing', (hit >= 0).mean().round(3), '| each arm', [(hit[arm == q] >= 0).mean().round(3) for q in (0, 1)])
