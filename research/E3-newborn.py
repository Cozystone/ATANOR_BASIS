"""E3: are some random newborn genomes already learners? The best newborns on one stream, re-scored on fresh streams."""
import importlib.util
import torch
spec = importlib.util.spec_from_file_location("speed", __file__.replace("E3-newborn.py", "E3-speed.py"))
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
dev = "cuda"; gen = torch.Generator(device=dev).manual_seed(7)
n, T = 65536, 2048
genome = S.newborn(n, gen, dev)
first = sum(S.life(genome, *S.stream(1, T, r, gen, dev), n) for r in (0.3, 0.7)) / 2      # the selecting streams
top = first.argsort()[:64]
g2 = tuple(a[top].repeat(256, 1) for a in genome)                                           # each of the 64 on 256 fresh streams
res = {}
for r in (0.3, 0.7):
    x, y = S.stream(256, T, r, gen, dev)
    res[r] = (S.life(g2, x.repeat_interleave(64, 0), y.repeat_interleave(64, 0), 1).view(256, 64).mean(0), float((y ** 2).mean()))
fresh = (res[0.3][0] + res[0.7][0]) / 2
zero = (res[0.3][1] + res[0.7][1]) / 2
i = int(fresh.argmin())
print(f"always-zero {zero:.4f}; best newborn on the selecting streams {float(first.min()):.4f}; the 64 best re-scored on fresh streams: "
      f"best {float(fresh.min()):.4f} (rho 0.3: {float(res[0.3][0][i]):.4f}, rho 0.7: {float(res[0.7][0][i]):.4f}), median {float(fresh.median()):.4f}")
print(f"share of all newborns better than always-zero on the selecting streams: {float((first < zero).float().mean()):.3f}")
