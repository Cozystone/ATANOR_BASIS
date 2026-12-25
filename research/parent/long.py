"""does a brain reared in lives of 64 looks stay whole when one life goes on for ten minutes?  python parent/long.py BRAIN"""
import sys; sys.path[:0] = ['parent']; F = sys.argv[1]; sys.argv = ['x', F, '300']; import days as Q, torch
src = open('parent/days.py', encoding='utf-8').read().split("if __name__")[0].replace("h = half[t >= 36]; h[0] += q.sum().item(); h[1] += N", "EIG[t * 8 // T].append(q.float().mean().item()); LIV[t * 8 // T].append(alive.float().mean().item())").replace("half[0][0] / half[0][1], half[1][0] / half[1][1]", "0, 0")
for way in ('true', 'off'):
    EIG, LIV = [[] for _ in range(8)], [[] for _ in range(8)]; sys.argv = ['x', F, '300']; exec(src); run(way, T=600); m = lambda x: sum(x) / max(1, len(x)); print(way, 'right at a call, by 75 seconds:', ' '.join('%.2f' % m(e) for e in EIG), '| alive', ' '.join('%.2f' % m(e) for e in LIV), flush=True)
