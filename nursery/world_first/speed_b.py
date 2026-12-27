"""Plan B, priced first: how many looks a second does a body in a physical world give (own eye 64x64, a hand of three joints it can see, skin, five loose things)?"""
import numpy as np,time,sys,multiprocessing as mp
def xml(g):
    c=lambda:' '.join('%.2f'%x for x in g.uniform(.1,1,3))+' 1'; o=''
    for i in range(5):
        t=['sphere','box','cylinder','capsule'][g.integers(4)]; r=g.uniform(.025,.05); s={'sphere':f'{r}','box':f'{r} {r} {r}'}.get(t,f'{r*.7} {r}'); o+=f'<body pos="{g.uniform(-.25,.25):.3f} {g.uniform(.12,.42):.3f} .06"><freejoint/><geom type="{t}" size="{s}" rgba="{c()}" density="300"/></body>'
    return f'''<mujoco><option timestep=".008"/><visual><global offwidth="64" offheight="64"/><quality shadowsize="0"/></visual><worldbody><light pos="0 0 2" dir="0 0 -1"/><geom type="plane" size="1 1 .1" rgba="{c()}"/><camera name="eye" pos="0 -.18 .55" xyaxes="1 0 0 0 .72 .69" fovy="60"/>
<geom type="box" size=".4 .01 .05" pos="0 .55 .05" rgba="{c()}"/><geom type="box" size=".01 .3 .05" pos="-.4 .25 .05" rgba="{c()}"/><geom type="box" size=".01 .3 .05" pos=".4 .25 .05" rgba="{c()}"/>
<body pos="0 -.05 .05"><joint name="a" axis="0 0 1" damping="1" range="-90 90" limited="true"/><geom type="capsule" fromto="0 0 0 0 .22 0" size=".02" rgba=".9 .7 .6 1"/><body pos="0 .22 0"><joint name="b" axis="0 0 1" damping="1" range="-140 140" limited="true"/><geom type="capsule" fromto="0 0 0 0 .18 0" size=".018" rgba=".9 .7 .6 1"/><body pos="0 .18 0"><joint name="c" axis="1 0 0" damping="1" range="-20 60" limited="true"/><geom name="hand" type="box" size=".035 .03 .015" pos="0 .03 0" rgba=".95 .75 .65 1"/></body></body></body>{o}</worldbody><actuator><motor joint="a" gear="2"/><motor joint="b" gear="1.5"/><motor joint="c" gear="1"/></actuator></mujoco>'''
def run(s):
    import mujoco; g=np.random.default_rng(s); W=[]
    for _ in range(5): m=mujoco.MjModel.from_xml_string(xml(g)); W.append((m,mujoco.MjData(m),mujoco.Renderer(m,64,64)))
    tp=tr=0; F=[]; t0=time.time()
    for k in range(300):
        m,d,r=W[k%5]; d.ctrl[:]=g.uniform(-1,1,3); a=time.time(); mujoco.mj_step(m,d,17); b=time.time(); r.update_scene(d,'eye'); f=r.render(); tr+=time.time()-b; tp+=b-a
        if k>294: F.append(f.copy())
    return 300/(time.time()-t0),tp/300*1e3,tr/300*1e3,np.stack(F)
if __name__=='__main__':
    for n in (1,8):
        with mp.Pool(n) as p: R=p.map(run,range(n))
        print(n,'processes: %.0f looks a second in all | physics %.1f ms, picture %.1f ms a look'%(sum(r[0] for r in R),np.mean([r[1] for r in R]),np.mean([r[2] for r in R])),flush=True)
    from PIL import Image; Image.fromarray(np.concatenate(list(R[0][3]),1)).resize((1600,320),0).save('out/plan_b_eye.png')
