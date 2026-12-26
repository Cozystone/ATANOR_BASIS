import sys, importlib.util; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, engine as E
sp=importlib.util.spec_from_file_location('old','fast9/engine_before_guard.py'); O=importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
D=E.DEV; torch.manual_seed(1); a=torch.randn(4,1000,device=D); b=a.clone(); x,y=E.Adam(a),O.Adam(b)
for i in range(50): g=torch.randn(4,1000,device=D)*3; x.step(a,g,1e-3); y.step(b,g,1e-3)
print('same as before on sound pushes', torch.equal(a,b), (a-b).abs().max().item())
c=a.clone(); g=torch.randn(4,1000,device=D); g[2,5]=float('inf'); x.step(a,g,1e-3); print('finite', a.isfinite().all().item(), 'third untouched', torch.equal(a[2],c[2]), 'others moved', [(a[k]!=c[k]).any().item() for k in (0,1,3)], x.bad.tolist())
