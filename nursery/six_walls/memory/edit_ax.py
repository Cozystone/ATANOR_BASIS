def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('turned.py', [("s.single(sum(int(torch.tensor(z).prod()) if len(z) else 1 for a, b, z in E.OFF.values()) if not hasattr(E, 'SIZE') else E.SIZE, E.DEV)", "s.single(max(b for a, b, z in E.OFF.values()), E.DEV)")])
edit('flock_life.py', [
 ("dreamt = has('dreamt'); AX = int(os.environ.get('AX', 12)); c_, d_ = rooms_of([(k, AX) for k in CHILD], 910001, (.2,)), rooms_of([('~', 16 * AX)], 910002, (0., .2)) if bool(dreamt.any()) else None; who_ =",
  "dreamt = has('dreamt'); AX = int(os.environ.get('AX', 0)) or max(12, -(-288 // min(WHO.count(w) for w in WHO)))      # rooms of a kind for every copy: all copies of one brain measure together, 4,608 lives for a brain, however few its copies (until 05:45 12 a copy: 192 lives for a child alone)\n    def many_rooms(plan, k, seed, floors): h_ = min(k, max(1, 1152 // (M * sum(n_ for _, n_ in plan)))); ps_ = [rooms_of([(x_, n_ * h_) for x_, n_ in plan], seed + 7 * i_, floors) for i_ in range(-(-k // h_))]; w_ = h_ * sum(n_ for _, n_ in plan); return lambda j: ps_[j // w_](j % w_)      # at most about a thousand lives on the card at a time\n    c_, d_ = many_rooms([(k, 1) for k in CHILD], AX, 910001, (.2,)), many_rooms([('~', 16)], AX, 910002, (0., .2)) if bool(dreamt.any()) else None; who_ ="),
 ("print(f'turned rule: axes of", "LIVES_ = [16 * AX * who_.count(b) for b in range(max(who_) + 1)]; print(f'turned rule: axes of"),
 ("'sheet', SHEET, 'files', FILES, flush=True)", "'sheet', SHEET, 'files', FILES, 'EVEN', EVEN, 'lives behind the axes', LIVES_ if TURN else 0, 'at once', AT_ONCE, 'home', AT_HOME, 'food', FOOD, os.environ.get('GIFTDIR', ''), flush=True)")])
