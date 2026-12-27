import mujoco,numpy as np
from PIL import Image
R='D:/ATANOR-experiments/robot_models/menagerie_two_arms/'
for f in ('toddlerbot_2xc/toddlerbot_2xc_pos.xml','unitree_g1/g1_with_hands.xml'):
    s=mujoco.MjSpec.from_file(R+f); m=s.compile(); d=mujoco.MjData(m); mujoco.mj_forward(m,d); print('==',f,'height of head',end=' ')
    print([(m.body(i).name,np.round(d.xpos[i],3).tolist()) for i in range(m.nbody) if any(k in m.body(i).name.lower() for k in('head','neck','torso','hand','wrist_yaw','gripper','palm'))])
    print('joints',[(m.joint(i).name,np.round(m.jnt_range[i],2).tolist()) for i in range(m.njnt) if not any(k in m.joint(i).name for k in('hip','knee','ankle','thumb','index','middle'))]); print('motors',m.nu,'step',m.opt.timestep,'geoms',m.ngeom,'sites',[m.site(i).name for i in range(m.nsite)][:12]); print('keys',[m.key(i).name for i in range(m.nkey)])
