"""Eight notebooks for a grown brain (12-27).  One core, one hand, one ear; what is kept (the sheets, the bank and how far each bank sheet is trusted) lies in G notebooks of which one is open.
At every look the notebook that knows the most of the things in view is opened (the open one stays when equal); if none knows a single one, a new one is begun, in the place of the one longest unused.  A closed one does not age.
Known = nearer than NEAR to one of the last 16 different things noted in it; places where nothing stands do not count.  Nobody says that the room has changed, and the child is not told which notebook is open.  No weight is changed.
use(J) makes plain_5.fresh and plain_5.beat keep notebooks, for any gate or room that goes through them; the first seven parts of the state are as ever."""
import torch, os
CARRY = os.environ.get('CARRY', '1') == '1'      # a new notebook begins with a copy of what the open one holds, not blank (12-27: begun blank, the brains lost gates 4 and 12)
NEED = int(os.environ.get('NEED', 3)); NEAR_ = float(os.environ.get('NEAR', .9))      # so many of the things in view must be known, or a new notebook is begun
NIGHT = os.environ.get('WHEN', 'night') == 'night'      # notebooks are changed only on waking: sleep(st) marks a night, the first look with things in it picks the book; awake, one book is used (so a life without a night is exactly as before)
G, NEAR, MANY, OWN = int(os.environ.get('BOOKS', 16)), NEAR_, 16, (1, 4, 5)
def sleep(st, who=None): w = st[15] | (torch.ones_like(st[15]) if who is None else who); return (*st[:15], w)
def use(J, count=None):
    fresh0, beat0, DEV = J.fresh, J.beat, J.DEV
    def shelf(st):
        M, n = st[0].shape[:2]; z = lambda *s, **k: torch.zeros(M, n, G, *s, device=DEV, **k); used = z(dtype=torch.bool); used[:, :, 0] = True
        return (*[z(*st[j].shape[2:], dtype=st[j].dtype) for j in OWN], torch.full((M, n, G, MANY, 8), 99., device=DEV), z(dtype=torch.long), used, z(), torch.zeros(M, n, dtype=torch.long, device=DEV), torch.zeros(M, n, dtype=torch.bool, device=DEV))
    def fresh(M, n, dt=torch.float32, opts=0): st = fresh0(M, n, dt, opts); return (*st, *shelf(st))
    def beat(p, look, store, lamp, sound, felt, st, opts, el=None):
        st, own, (B, at, used, age, on, woke) = list(st[:7]), list(st[7:10]), st[10:]; M, n = look.shape[:2]; i, j = torch.arange(M, device=DEV)[:, None].expand(M, n), torch.arange(n, device=DEV)[None].expand(M, n)
        v = look.float(); real = v.abs().sum(3) > 1e-6; near = lambda b: (v[:, :, None, :, None] - b[:, :, :, None]).norm(dim=5).amin(4) < NEAR
        k = (near(B) & real[:, :, None]).sum(3).float().masked_fill(~used, -1); most, best = k.max(2); have = k[i, j, on]; new = (most < real.sum(2).clamp(max=NEED)) & real.any(2); to = torch.where((have >= most) & ~new, on, best); slot = torch.where(used, age, 1e9).argmax(2); to = torch.where(new, slot, to)
        # a book with nothing in it yet (the first look of a life) is simply written in
        empty = (at[i, j, on] == 0); to = torch.where(empty, on, to); new = new & ~empty
        if NIGHT: to = torch.where(woke, to, on); new = new & woke; woke = woke & ~real.any(2)
        turn = (to != on) | new
        if bool(turn.any()):
            w = lambda x, d: x.view(M, n, *[1] * (d - 2)); 
            for q, o in enumerate(OWN):
                keep = own[q].clone(); keep[i, j, on] = st[o]; got = keep[i, j, to]; got = torch.where(w(new, got.dim()), st[o] if CARRY else torch.zeros_like(got), got); st[o] = torch.where(w(turn, got.dim()), got, st[o]); own[q] = keep
            B, at = B.clone(), at.clone(); a, b, c = i[new], j[new], to[new]; B[a, b, c] = 99.; at[a, b, c] = 0; on = to
        used = used.clone(); used[i, j, on] = True; age = age + 1; age[i, j, on] = 0; B, at = B.clone(), at.clone()
        for q in range(v.shape[2]):
            m = real[:, :, q] & ((v[:, :, None, q] - B[i, j, on]).norm(dim=3).amin(2) >= NEAR); a, b, c = i[m], j[m], on[m]; B[a, b, c, at[a, b, c] % MANY] = v[a, b, q]; at[a, b, c] += 1
        if count is not None: count['new'] = count.get('new', 0) + new.float().mean(1); count['turn'] = count.get('turn', 0) + turn.float().mean(1)
        lg, val, fo, out = beat0(p, look, store, lamp, sound, felt, tuple(st), opts, *(() if el is None else (el,))); return lg, val, fo, (*out[:7], *own, B, at, used, age, on, woke)
    J.fresh, J.beat, J.night = fresh, beat, sleep
