"""The small physical table (gate 8, second piece; 12-24). A company's arm, unchanged in shape and strength (SO-ARM100, The Robot Studio, Apache-2.0, from google-deepmind/mujoco_menagerie 0b8773ab). Two joints free: Rotation (turning at the base) and Pitch (the shoulder); the other four are held still. Three things lie within reach.
What may differ from life to life: which way and how strongly each push turns, where the arm stands turned, where the things lie. Nothing here moves by itself or tells the infant anything."""
import os, mujoco, numpy as np
HOME = 'D:/ATANOR-experiments/robot_models/menagerie_so100/trs_so_arm100/so_arm100.xml'
FREE, HELD = ('Rotation', 'Pitch'), dict(Elbow=1.5, Wrist_Pitch=1., Wrist_Roll=1.57, Jaw=0.)
FOVY, AIM, HALF = float(os.environ.get('FOVY', 30)), tuple(float(x) for x in os.environ.get('AIM', '0,-.25,.05').split(',')), float(os.environ.get('HALF', .022))      # how wide the eye over the table sees (degrees), where it looks, half the size of a thing in metres. Defaults: as every arm infant to 12-24 05:20
def table(things=3, radius=.27, seed=0, colours=((.85, .2, .2, 1), (.2, .45, .9, 1), (.95, .8, .2, 1)), eye=(0, -.78, .42)):
    s = mujoco.MjSpec.from_file(HOME); s.option.timestep = .004
    for k in list(s.keys): s.delete(k)
    w = s.worldbody; w.add_light(pos=[.3, -.6, 1.5], dir=[-.2, .3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[.5, .5, .5], specular=[.1, .1, .1]); s.visual.headlight.ambient[:] = .3; s.visual.headlight.diffuse[:] = .25; s.visual.headlight.specular[:] = 0; s.visual.global_.offwidth, s.visual.global_.offheight = 960, 720
    s.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.9, .93, .96], rgb2=[.65, .72, .8], width=64, height=384)
    w.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[.8, .8, .05], rgba=[.78, .74, .68, 1])
    if eye:      # head: stands across the table and looks down at the things and the hand (from behind the shoulder the arm hid a thing in up to 78 of 100 postures, from here in none); wrist: rides on the hand
        look = lambda p, q: (lambda f: (lambda x: [*x, *np.cross(-f, x)])(np.cross(f, [0, 0, 1]) / np.linalg.norm(np.cross(f, [0, 0, 1]))))((np.array(q) - p) / np.linalg.norm(np.array(q) - p))
        for b, nm, pos, ax, fov in ((w, 'head', list(eye), look(np.array(eye), list(AIM)), FOVY), (s.body('Fixed_Jaw'), 'wrist', [0, -.02, .055], [1, 0, 0, 0, -.35, -.94], 70)):
            c = b.add_camera(name=nm, pos=pos, fovy=fov); c.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES; c.alt.xyaxes = ax
    r = np.random.default_rng(seed); at = np.linspace(-.8, .8, things) + r.uniform(-.12, .12, things)
    for i, q in enumerate(at):
        b = w.add_body(name=f'thing{i}', pos=[radius * np.sin(q), -.0452 - radius * np.cos(q), HALF + .003]); b.add_freejoint(); g = [mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE][i % 3]; b.add_geom(name=f'thing{i}', type=g, size=[HALF] * 3, rgba=colours[i % 3], mass=.03, friction=[1, .02, .002])
    for j, v in HELD.items():
        e = s.add_equality(); e.type = mujoco.mjtEq.mjEQ_JOINT; e.name1 = j; e.data[0] = v; e.solref = [.01, 1]
        for a in s.actuators:
            if a.name == j: s.delete(a)
    m = s.compile(); d = mujoco.MjData(m)
    for j, v in HELD.items(): d.joint(j).qpos[0] = v
    d.joint('Pitch').qpos[0] = -1.8; d.ctrl[:] = [0, -1.8]; mujoco.mj_forward(m, d); return m, d
def tip(m, d): return d.geom('fixed_jaw_pad_1').xpos.copy()
def touched(m, d):
    """which thing the arm is touching now (-1: none)"""
    for c in d.contact[:d.ncon]:
        n = [m.geom(int(g)).name for g in c.geom]; b = [m.geom_bodyid[int(g)] for g in c.geom]
        for i in (0, 1):
            if n[i].startswith('thing') and b[1 - i] and not n[1 - i].startswith('thing'): return int(n[i][5:])
    return -1
