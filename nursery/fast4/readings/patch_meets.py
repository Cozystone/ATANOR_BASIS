# 12-25 07:14: (1) a scene that lasts long (8 s in room H, 4 s in room P) draws the eye when it changes: in rearing, among lives of uneven looks, a look falls at that very moment at a share of the changes (never sooner than .25 s after the look before).  (2) the lives at four looks a second go mostly to the rooms where a birth loses most at that pace
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('life.cu', [
 ("const float* uneven, const float* runs, float gap, float span,", "const float* uneven, const float* runs, const float* meets, float gap, float span,"),
 ("24 looks a run on the average; gap: 0 as reared", "24 looks a run on the average; meets: in lives of uneven looks, the share of the changes of a long scene (rooms H and P) at which a look falls at that very moment; gap: 0 as reared"),
 ("float dt = gap > 0 ? gap : steady ? pace : thin ? .25f * expf(2.0794415416798357f * g.f()) : 1.f;\n", "float dt = gap > 0 ? gap : steady ? pace : thin ? .25f * expf(2.0794415416798357f * g.f()) : 1.f;\n    if (gap == 0 && thin && meets[m] > 0 && (kd == RH || kd == RP)) { float len = kd == RH ? 8.f : 4.f, left = len - fmodf(wd.now + EP, len) + EP; if (left < dt && g.f() < meets[m]) dt = fmaxf(.25f, left); }\n"),
])
patch('engine.py', [
 ("uneven=None, gap=1., span=0., runs=None):", "uneven=None, gap=1., span=0., runs=None, meets=None):"),
 ("runs: the share of those in which the looks come in runs of one pace);", "runs: the share of those in which the looks come in runs of one pace, meets: the share of the changes of a long scene at which a look falls at that very moment);"),
 ("runs = torch.zeros(M, device=DEV) if runs is None else runs.float();", "runs, meets = [torch.zeros(M, device=DEV) if q is None else q.float() for q in (runs, meets)];"),
 ("TF, TI, TN, T, uneven, runs, float(gap)", "TF, TI, TN, T, uneven, runs, meets, float(gap)"),
])
patch('rear.py', [
 ("uneven=0, runs=0, miss=0", "uneven=0, runs=0, meets=0, miss=0"), ("'uneven', 'runs', 'miss'", "'uneven', 'runs', 'meets', 'miss'"),
 ("RUNS_ = torch.tensor([float(j['runs']) for j in JOBS], device=DEV);", "RUNS_ = torch.tensor([float(j['runs']) for j in JOBS], device=DEV); MEETS = torch.tensor([float(j['meets']) for j in JOBS], device=DEV);"),
 ("dict(uneven=UNEVEN, gap=0., runs=RUNS_)", "dict(uneven=UNEVEN, gap=0., runs=RUNS_, meets=MEETS)"),
 ("def quick_rooms(): return rooms([shares(j, n * 64 // Q_LOOKS) for j in JOBS]) if QUICK else None",
  "def quick_shares(j, n):      # the lives at four looks a second: mostly in the rooms where this birth loses most at that pace\n    z = {k: (.015 + max(0., min(.3, j.get('drop', {}).get(k, 0.) * (.5 if k == 'N' else 1.)))) ** float(j['sharp']) for k in j['rooms']}; t = sum(z.values()); q = {k: int(n * v / t) for k, v in z.items()}; q[j['rooms'][0]] += n - sum(q.values()); return q\ndef quick_rooms(): return rooms([quick_shares(j, n * 64 // Q_LOOKS) for j in JOBS]) if QUICK else None"),
 ("                j['steer'] = steer; ", "                if PC is not None: j['drop'] = {k: round(float(PC[m, i, 0] - PC[m, i, 2]), 3) for i, k in enumerate(R8)}\n                j['steer'] = steer; "),
 ("steer=[j.get('steer', {}) for j in JOBS])", "steer=[j.get('steer', {}) for j in JOBS], drop=[j.get('drop', {}) for j in JOBS])"),
 ("[j.update(gap=a, H=b, **(dict(steer=c) if c else {})) for j, a, b, c in zip(JOBS, q['gap'], q['H'], q.get('steer', [{}] * len(JOBS)))]", "[j.update(gap=a, H=b, drop=d, **(dict(steer=c) if c else {})) for j, a, b, c, d in zip(JOBS, q['gap'], q['H'], q.get('steer', [{}] * len(JOBS)), q.get('drop', [{}] * len(JOBS)))]"),
])
