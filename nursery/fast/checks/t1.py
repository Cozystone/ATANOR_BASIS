import time, torch, engine as E
from engine import *
th = born([1, 2, 3, 4]); print('brain', SIZE, 'packed', STRIDE, flush=True)
n = 2048; kinds = rooms([{k: n // 9 + (n % 9 if k == 'A' else 0) for k in KINDS}] * 4); S = torch.cuda.synchronize
for i in range(4): S(); t = time.time(); Z = live(th, kinds, 5 + i); S(); print(f'living 4 x {n}: {(time.time() - t) * 1e3:.0f} ms', 'card GB', round(torch.cuda.memory_reserved() / 1e9, 2), flush=True)
print(Z[6].view(-1, 8).mean(0))
