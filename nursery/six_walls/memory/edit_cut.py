def edit(path, pairs):
    t = open(path, encoding='utf-8').read()
    for a, b in pairs: assert t.count(a) == 1, (path, t.count(a), a[:90]); t = t.replace(a, b)
    open(path, 'w', encoding='utf-8', newline='\n').write(t)
L = 'WORK/nursery/night/live/'
edit(L + 'join_flock2.py', [
 ("KEEP = os.environ.get('KEEP') == '1'\n", "KEEP, CUT = os.environ.get('KEEP') == '1', os.environ.get('CUT') == '1'      # CUT=1: the memory at the head of every visit, not of every fourth ; handed over after the place has called back what was held there\n"),
 ("            if KEEP and iv_ % 4 == 0: held.append([x.numpy().copy() for x in st])\n", "            if KEEP and not CUT and iv_ % 4 == 0: held.append([x.numpy().copy() for x in st])\n"),
 ("                lg, v_, _, st = J.beat(p, look[:, None],", "                if KEEP and CUT and t == 0: held.append([x.numpy().copy() for x in st])\n                lg, v_, _, st = J.beat(p, look[:, None],"),
])
edit(L + 'join_life2.py', [
 ("'night/live/join_flock.py'", "'night/live/join_flock2.py'"),
 ("PER = int(os.environ.get('PER', 16)); SHEET", "PER = int(os.environ.get('PER', 16)); CUT = os.environ.get('CUT') == '1'; WARM, LEN = (0, 64) if CUT else (WARM, LEN); SHEET"),
 ("KEPT_, NOFEEL, SLOW, CHECKED, HELD = has('@kept')", "assert not CUT or all('@kept' in r for r in RULE), 'cut at the doors only with the memory of then'; KEPT_, NOFEEL, SLOW, CHECKED, HELD = has('@kept')"),
 ("begin = ([st_[0]] if HELD[0] is None else [HELD[0], *st_[:-1]]) if st_ else None;", "begin = (st_ if CUT else [st_[0]] if HELD[0] is None else [HELD[0], *st_[:-1]]) if st_ else None;"),
 ("learn(L if tail is None else np.concatenate([tail, L], 1), Dm, begin); tail = L[:, -WARM:].copy();", "learn(L if tail is None else np.concatenate([tail, L], 1), Dm, begin); tail = L[:, -WARM:].copy() if WARM else None;"),
 ("    c = lambda x: x[:1, :T, :1].contiguous();", "    T = min(T, X.shape[1]); c = lambda x: x[:1, :T, :1].contiguous();"),
 ("  ..@still     the core's own links", "  CUT=1        (12-30 07:00) what is learnt from are single visits of 64 looks, four to a push, each from the memory she had when she came in (no looks for warming) ; needed as soon as a place calls something back at the door (na's scene.py)\n  ..@still     the core's own links"),
])
