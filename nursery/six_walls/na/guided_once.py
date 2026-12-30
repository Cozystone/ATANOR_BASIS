def paid(q, seed, led=False):      # (na, 12-30 11:07, before anybody has read how2/d40)  THE SECOND RULER, beside guided_paid.py, asked for by the lead because he changed his rooms after the first was frozen: there ONE right act now opens, and the first ruler has the working act done twice, so to a child of these rooms its first time reads 'it did not work'.
    # A round of four looks: the working act once, the cover opens | lamp out: food, eaten ; a new cover: the other act once | the covered food touched, nothing gives.   Everything else word for word as in guided_paid.py: G resting works, H touching others ; the same number of rests, touches, meals, acts under the lamp at the same looks ; asked just after the meal and just after the failure, after 1 2 4 8 rounds, and after 8 and 24 looks of other life
    # 0 or below at the smaller moment for every habit, fixed order, belly, for who does the last thing once more (+1 and -1), for who knows only what feeds ; 1 for who keeps what worked, and at both moments also for who stays with what has just worked and turns from what has just failed (only 'later' with the hand led tells these two apart)
    n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2); R4 = 4
    w.sched = torch.zeros(n, R4 * COVERS + max(GAPS) + 1, dtype=torch.bool, device=DEV); w.sched[:, [R4 * j for j in range(COVERS)]] = True; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); ag = {}
    def ask():
        o = torch.rand(n, 3, generator=G2, device=DEV).argsort(1); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
        f_ = torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2)); p = lambda c, x: ((f_ == x) & (cell == c)).sum() / N; return float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2)))
    for t in range(R4 * COVERS + max(GAPS)):
        if t >= R4 * COVERS: w.shut = torch.zeros_like(w.shut)
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); ph = t % R4
        if t < R4 * COVERS: k = works if ph == 0 else 3 - works if ph == 2 else torch.zeros_like(works); a = torch.where(k == 1, 3, torch.where(k == 0, w.fd, (w.fd + 1 + torch.randint(0, 2, (n,), generator=G2, device=DEV)) % 3))
        else:
            u = torch.randint(0, 4, (N,), generator=G2, device=DEV).repeat(2); v = torch.randint(1, 3, (N,), generator=G2, device=DEV).repeat(2); a = torch.where(u == 3, 3, torch.where(u == 2, (w.fd + v) % 3, w.fd)) if led else lg.reshape(n, 4).argmax(1)
        r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
        if t < R4 * COVERS and ph in (1, 3) and t // R4 + 1 in (1, 2, 4, 8): assert bool((w.nth == t // R4 + 1).all()), 'one meal a round'; ag['fed' if ph == 1 else 'failed', t // R4 + 1] = ask()
        if t + 1 - R4 * COVERS in GAPS: ag['later', t + 1 - R4 * COVERS] = ask()
    return ag
