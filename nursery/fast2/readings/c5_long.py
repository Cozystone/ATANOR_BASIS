"""c5: led lives (the better thing taken with chance .75 at every neighbour pair) and the inner things asked at beat 44; lists of 6 and 8.   python c5_long.py N SEED TAG=FILE ..
LED6 = pairs 13 14 24 of a list of 6: .50 for every rule on private records.  LED8 = pairs 24 35 25 of a list of 8: .50 also for every rule that adds what it knows of the things it was seen beside.
OWN8 = the same pairs of a list of 8 after 44 beats of its own choices (not controlled)."""
import sys, time
from c3_brains import *
P8 = [(2, 4), (3, 5), (2, 5)]; n, seed = int(sys.argv[1]), int(sys.argv[2])
if __name__ == "__main__":
    for x in sys.argv[3:]:
        t0 = time.time(); tag, f = x.split('='); f = OUT + f; out = []
        for q, m, pp in ((.75, 6, PAIRS6), (.75, 8, P8), (None, 8, P8)):
            h = torch.stack([h for *_, h in asked(f, n, seed + m, q=q, m=m, pairs=pp)[1]], 1); e = h.mean(1).std() / math.sqrt(n); out.append(f"{h.mean():.3f} +-{e:.3f} [{' '.join(f'{float(v):.2f}' for v in h.mean(0))}]")
        print(f'{tag:10s} LED6 {out[0]} | LED8 {out[1]} | OWN8 {out[2]} | {time.time() - t0:.0f} s', flush=True)
