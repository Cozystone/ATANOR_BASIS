"""c3: the grown brains in room G, my room and my net.   python c3_brains.py N SEED TAG=FILE ..
exam form, greedy: right, right where misled, four-record set; what the misses are; made to choose between the two real things.  Then at beat 44 each inner pair asked of a copy: WEIGHED (mine), four-record set. Then a led life (q .75): the inner pairs, right in .50 for any rule on private records."""
import sys, time
from reader import *

def step(b, room, rec, t, lo, hi, fe, lead=None):
    look, at = room.scene(lo, hi); w = b.beat(look, room.store, fe); i = room.i
    a = w.argmax(1) if lead is None else at[i, lead]                     # lead: 0 the better thing, 1 the worse one
    took = torch.where(a == at[:, 0], 0, torch.where(a == at[:, 1], 1, torch.where(a == 3, 3, 2))); pick = (w[i, at[:, 0]] < w[i, at[:, 1]]).long()
    r = room.feel(torch.where(took == 0, GAIN, torch.where(took == 1, -GAIN, 0.))); live = room.alive; rec.note(t, lo, hi, took, r); return took, pick, felt(look, a, r)

def exam(f, n, seed, **kw):
    room = Room(n, seed); rec = Record(n, 6); b = Brain(f, n, **kw); fe = torch.zeros(n, 17); T = Tally()
    with torch.no_grad():
        for t in range(BEATS):
            lo, hi, ask = room.pair(t); mis, four = rec.misled(lo, hi), rec.four(lo, hi); took, pick, fe = step(b, room, rec, t, lo, hi, fe); ok = took == 0
            T.add('right', ok, ask); T.add('mis', ok, ask & mis); T.add('four', ok, ask & four); T.add('wrong', took == 1, ask); T.add('blank', took == 2, ask); T.add('rest', took == 3, ask); T.add('choose', pick == 0, ask); T.add('choose mis', pick == 0, ask & mis); T.add('choose four', pick == 0, ask & four)
            if 24 <= t < 44:
                T.add('near', ok, ~ask)
                for k in range(5): T.add(f'near{k}', ok, lo == k)
    return T

def asked(f, n, seed, q=None, m=6, pairs=PAIRS6, far_at=44, **kw):
    """44 beats of its own life (or led), then every pair of `pairs` asked of a copy; wishes only, so rest and the empty place do not enter"""
    room = Room(n, seed, m, far_at=far_at); rec = Record(n, m); b = Brain(f, n, **kw); fe = torch.zeros(n, 17); g = torch.Generator().manual_seed(seed + 77); ans = []
    with torch.no_grad():
        for t in range(far_at): lo, hi, _ = room.pair(t); _, _, fe = step(b, room, rec, t, lo, hi, fe, None if q is None else (torch.rand(n, generator=g) >= q).long())
        st = b.copy()
        for x, y in pairs: b.put(st); lo, hi = torch.full((n,), x), torch.full((n,), y); look, at = room.scene(lo, hi); w = b.beat(look, room.store, fe); ans.append((lo, hi, (w[room.i, at[:, 0]] > w[room.i, at[:, 1]]).float()))
    return rec, ans

def both(f, n, seed, **kw):
    rec, ans = asked(f, n, seed, **kw); life = torch.arange(n).repeat(3); hit = torch.cat([h for *_, h in ans]); A, B = torch.cat([features(rec, lo) for lo, *_ in ans]), torch.cat([features(rec, hi) for _, hi, _ in ans]); four = torch.cat([rec.four(lo, hi) for lo, hi, _ in ans]); mis = torch.cat([rec.misled(lo, hi) for lo, hi, _ in ans])
    return hit, mis, four, weighed(chance_of_truth(A, B, life), hit, life)

if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    for x in sys.argv[3:]:
        t0 = time.time(); tag, f = x.split('='); f = OUT + f; T = exam(f, n, seed); hit, mis, four, (s, e, sh, good) = both(f, n // 2, seed + 1); led = asked(f, n // 2, seed + 2, q=.75)[1]; L = torch.cat([h for *_, h in led])
        print(f"{tag:10s} right {T.get('right'):.3f} +-{T.se('right'):.3f} misled {T.get('mis'):.3f} +-{T.se('mis'):.3f} (share {T.n('mis') / T.n('right'):.2f}) four {T.get('four'):.3f} +-{T.se('four'):.3f} ({T.n('four') / T.n('right'):.2f}) | wrong {T.get('wrong'):.3f} rest {T.get('rest'):.3f} blank {T.get('blank'):.3f} | made to choose {T.get('choose'):.3f} misled {T.get('choose mis'):.3f} four {T.get('choose four'):.3f} | neighbours 24-43 {T.get('near'):.2f} by place {' '.join(f'{T.get(chr(110) + chr(101) + chr(97) + chr(114) + str(k)):.2f}' for k in range(5))} | beat 44: {hit.mean():.3f}, WEIGHED {s:.3f} +-{e:.3f} ({sh:.2f}), four {float(hit[four].mean()):.3f} (n {int(four.sum())}) | LED {L.mean():.3f} +-{float(L.std()) / math.sqrt(n // 2 * 2):.3f} [{' '.join(f'{float(h.mean()):.2f}' for *_, h in led)}] | {time.time() - t0:.0f} s", flush=True)
