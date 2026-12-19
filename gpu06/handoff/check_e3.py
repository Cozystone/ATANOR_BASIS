"""Read 06 bytes with a separate decoder, then use Claude E3's public life function."""
import subprocess,hashlib,json
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
fixture=json.loads((root/'fixture.json').read_text())
src=subprocess.check_output(['git','show','9f4cd3f:research/E3-speed.py'])
scope={'__name__':'e3_reference'}
exec(compile(src,'E3-speed.py','exec'),scope)
raw=[bytes.fromhex(g['hex']) for g in fixture['genomes']]
assert all(hashlib.sha256(b).hexdigest()==g['sha256'] for b,g in zip(raw,fixture['genomes']))
words=np.frombuffer(b''.join(raw),dtype='<u4').reshape(-1,32)
assert all((a[:24]!=0).sum()==a[28] for a in words)
v=torch.tensor(words[:,:24].astype('int64'),device='cuda')
read=torch.tensor(words.view('<i2')[:,48:56].astype('f')/32767,device='cuda')
g=(v%8,(v//8)%8,(v//64)%16,((v//1024)%2).bool(),(v//2048).float()/32768,read)
x,y=torch.tensor(fixture['xy'],device='cuda').T
loss=scope['life'](g,x[None,:],y[None,:],len(raw)).cpu().numpy()
diff=np.abs(loss-fixture['gpu_mse'])
print(loss,diff,diff.max())
assert diff.max()<=1e-5
