import ast
f = 'hand/body.py'; s = open(f, encoding='utf-8').read()
def put(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
put("s.laws, s.steady, s.traces = {}, False, [(0, [])] * n;", "s.laws, s.steady, s.traces = {}, False, [(0, [])] * n; s.seats, s.seat_ = False, [(0, None, None)] * n;")
put("    def steadied(s, me, visit, XY, nb, z):", """    def seat(s, i, visit, q):      # B.seats (09:55): which of my three places each thing I see belongs to (q: where I see them, left to right).  The one whose place is where it stands; what stands where nothing stood takes an empty one, so that left to right is kept if it can be; none empty: the one whose thing I have not seen for longest.  All that is kept is where on the table each of the three places is, until the next table; a place whose thing I do not see now is told to nobody and cannot be reached for
        if not np.broadcast_to(s.seats, s.n)[i]: return list(range(len(q)))
        if s.seat_[i][0] != visit: s.seat_[i] = (visit, np.full((3, 2), np.nan), np.full(3, -1))
        _, P, when = s.seat_[i]; D = np.nan_to_num(np.linalg.norm(q[:, None] - P[None], axis=2), nan=1e9); js = [-1] * len(q)
        while D.min() < NEAR: a, b = np.unravel_index(D.argmin(), D.shape); js[a] = int(b); D[a] = 1e9; D[:, b] = 1e9
        for a in range(len(q)):
            if js[a] >= 0: continue
            free = [b for b in range(3) if b not in js]; empty = [b for b in free if np.isnan(P[b, 0])]; js[a] = min(empty, key=lambda b: (sum((P[c, 0] < q[a, 0]) != (c < b) for c in range(3) if c != b and not np.isnan(P[c, 0])), abs(b - a))) if empty else min(free, key=lambda b: when[b]); P[js[a]] = q[a]
        for a, b in enumerate(js): P[b] = q[a]; when[b] = s.clock
        return js
    def steadied(s, me, visit, XY, sees, z):""")
put("            v, th = s.traces[i]; th = [h for h in th if s.clock - h[3] <= 6] if v == visit else []; P = np.asarray(XY[m][:nb[m]], float); new = [];", "            v, th = s.traces[i]; th = [h for h in th if s.clock - h[3] <= 6] if v == visit else []; js = np.where(sees[m])[0]; P = np.asarray(XY[m][js], float); new = [];")
put("                c = z[m, j].cpu().numpy().astype(float); h = None", "                c = z[m, js[j]].cpu().numpy().astype(float); h = None")
put("q[0], q[3] = P[j].copy(), s.clock; z[m, j] = torch", "q[0], q[3] = P[j].copy(), s.clock; z[m, js[j]] = torch")
put("    def went(s, i, visit, a, b):      # I pushed it from a to b: it is still the same thing\n", """    def went(s, i, visit, a, b):      # I pushed it from a to b: it is still the same thing
        if s.seat_[i][0] == visit:
            P = s.seat_[i][1]; d = np.nan_to_num(np.linalg.norm(P - a, axis=1), nan=1e9)
            if d.min() < SURE_AT: P[d.argmin()] = np.nan if b is None else b
""")
put("s.nb = np.zeros(n, int); s.XY = np.zeros((n, 3, 2));", "s.nb = np.zeros(n, int); s.sees, s.nth = np.zeros((n, 3), bool), np.zeros((n, 3), int); s.XY = np.zeros((n, 3, 2));")
put("b = Fd.box(q); s.nb[i] = len(q); left = [0, 1, 2]\n                    for j in range(len(q)):\n                        s.XY[i, j] = q[j]; s.C[i, j] = crop(s.X[i], b[j]); d = np.array([np.linalg.norm(S[i, t] - q[j])", "b = Fd.box(q); s.nb[i] = len(q); left = [0, 1, 2]; js = B.seat(s.me[i], s.visit, q); s.sees[i, js] = True; s.nth[i, :len(q)] = js\n                    for a_, j in enumerate(js):\n                        s.XY[i, j] = q[a_]; s.C[i, j] = crop(s.X[i], b[a_]); d = np.array([np.linalg.norm(S[i, t] - q[a_])")
put("B.follow(s.me[i], s.visit, s.XY[i, :s.nb[i]], s.C[i, :s.nb[i]])", "B.follow(s.me[i], s.visit, s.XY[i, js], s.C[i, js])")
put("super().sense(); on = torch.tensor(np.arange(3)[None] < s.nb[:, None], device=I.DEV).float()[..., None];", "super().sense(); on = torch.tensor(s.sees, device=I.DEV).float()[..., None];")
put("B.steadied(s.me, s.visit, s.XY, s.nb, z8)", "B.steadied(s.me, s.visit, s.XY, s.sees, z8)")
put("(r.random(n) * s.nb).astype(int), a_)", "s.nth[i, (r.random(n) * s.nb).astype(int)], a_)")
put("go = (a_ < 3) & (a_ < s.nb); G, V, Y = B.reach(s.XY, s.me); sees = np.arange(3)[None] < s.nb[:, None];", "go = (a_ < 3) & s.sees[i, np.minimum(a_, 2)]; G, V, Y = B.reach(s.XY, s.me); sees = s.sees;")
put("d = np.linalg.norm(s.XY[m, :s.nb[m]] - xy, axis=1); s.met_at[m] = d.argmin()", "d = np.where(s.sees[m], np.linalg.norm(s.XY[m] - xy, axis=1), 1e9); s.met_at[m] = d.argmin()")
put("c['wished'] += ask & (wish < s.nb) &", "c['wished'] += ask & (wish < 3) & s.sees[i, jw] &")
ast.parse(s); open(f, 'w', encoding='utf-8', newline='\n').write(s); print('put')
