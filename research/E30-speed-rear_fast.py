"""rear43.main for several lineages in one process: one batch of living, then each lineage's own gradient step (step36 unchanged, 128 lives x 384 beats each).
python rear_fast.py <updates> <out folder> 0 1 2 3 4      (arm T only)"""
import boot, sys, json, gc, time
from pathlib import Path
import numpy as np, torch
import fast as Fa
import rear43 as R
from world32 import Rooms
def main(ups, out, ids):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); st = [R.load(i) for i in ids]; hist = [[] for _ in ids]; t0 = time.time()
    for u in range(1, ups + 1):
        ws = [Fa.small(Rooms, 128, 59000000 + 10000 * i + u) for i in ids]
        for v in st: v[0].eval()
        bs = Fa.lived_many([v[0] for v in st], [v[3] for v in st], [v[4] for v in st], ws); ends = [float(w.alive.float().mean()) for w in ws]
        for j, (i, v) in enumerate(zip(ids, st)):
            v[0].train(); o = R.step36(v[0], v[1], bs[j], 1); hist[j].append(dict(u=u, alive=ends[j], **{k: float(x) for k, x in o.items()}))
            if u % 10 == 0 or u < 3: print('T', i, u, f"alive at end, last ten {np.mean([h['alive'] for h in hist[j][-10:]]):.3f} foretell {o['foretell']:.3f} far {o.get('far', 0):.3f} {time.time()-t0:.0f}s", flush=True)
            if u % 50 == 0 or u == ups: torch.save(v[0].state_dict(), out / f'T{i}_{u}.pt'); (out / f'T{i}.json').write_text(json.dumps(hist[j]))
        for w in ws: w.d = None
        del ws, bs
        if u % 50 == 0: gc.collect()
if __name__ == '__main__': main(int(sys.argv[1]), sys.argv[2], [int(v) for v in sys.argv[3:]])
