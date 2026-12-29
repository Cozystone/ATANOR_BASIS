import os; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch
for f in ('mouth_c.pt', 'heard2_1.pt'):
    s = torch.load(f, map_location='cpu'); T = s['throat.weight']; d = T.diagonal(); print(f, 'throat: on the line', [round(float(x), 2) for x in d], '| off the line, largest', round(float((T - torch.diag(d)).abs().max()), 3), '| keep', round(float(s['keep'].sigmoid()), 4), '| own wires size', round(float(s['own.weight'].norm()), 3), 'bias', round(float(s['own.bias'].norm()), 3))
