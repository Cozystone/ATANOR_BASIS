"""One learning step on the same lives: the old file, the new file with SPLIT off (must be the same to the last digit), and with SPLIT on (must differ, stay finite, move about as far).   python splitcheck.py old|new"""
import os,sys; os.environ.update(CUDA_VISIBLE_DEVICES='-1',HUNGRY='D',HUNGER='2',MICRO='2')
if sys.argv[1]=='old': import importlib.util as u,shutil; sys.path.insert(0,'.'); z=u.spec_from_file_location('flock','trial/done/flock_before_split.py'); F=u.module_from_spec(z); z.loader.exec_module(F)
else: import flock as F
import torch
p={k:v.float()[None] for k,v in torch.load('out/Aunit81.pt',weights_only=True).items() if k!='eye'}; q0={k:v.clone() for k,v in p.items()}; o=F.Adam(p); g=torch.Generator().manual_seed(2)
Z=F.live('unit',p,[{k:24 for k in 'ADGHKNPR'}],g,harm=torch.ones(1),act=True); F.learn('unit',p,o,Z,g)
print(sys.argv[1],os.environ.get('SPLIT','0'),'moved',float(sum(((p[k]-q0[k])**2).sum() for k in p).sqrt()),'sum',float(sum(v.double().sum() for v in p.values())),'finite',all(bool(v.isfinite().all()) for v in p.values()),'t',o.t.tolist())
