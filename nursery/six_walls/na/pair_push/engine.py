"""The fast nursery (begun 12-24 23:55). Same rooms, same net (corr), same learning as flock.py; only the machinery is new.
   living    life.cu: a whole life, rooms and brain together, in one launch on the card, one thread a life
   learning  the same whole-life PPO, every loop over the 64 beats replaced by one stroke
What is reared here is examined for the record by the old, untouched code (g3.py look / being.py look), so a slip in this file can cost learning but cannot flatter a score.
   python engine.py check       net, learning and rooms against the old code
   python engine.py time M N    M births, N lives each"""
import os, sys, time, math
from pathlib import Path
import torch
from torch.nn import functional as f_
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent), str(HERE)]; os.chdir(HERE.parent)
_argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import rt, flock as F, broad as Bd, infant2 as I, rooms4 as R4
sys.argv = _argv
from infant2 import DEV, K, D, A, W, L
KINDS = 'ADGHKNPRUV'; H, Q, P, NX = 176, 12, 24, 51; HID, GREEDY, WIPE, RECORD, SILENT, SWAPPED, ANSWER, DICE, TIMING, DOORS, LAWLESS, KEEPMAP, HALFBELLY = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096
DRAWN = os.environ.get('FIRM') is None
FIRM = float(os.environ.get('FIRM', 4.3))
# ---------------------------------------------------------------- a brain as one row of numbers
HANDS, AFTER, GAINS, UNSURE, BACK, ASK, WIDE, SAME, TWO, PAST, STILL, TIME, TRACE, BIND, ONCE, EVENT, LAW, SLOW, AON, GLANCE, XL, XU = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 24, D + K + 1 + W
TASTE = 4194304      # gift 4194304: what is felt of an act is what it did to the body (food, harm), a second of it, not how much better off the infant is for it: a full belly dulls the second, not the first (12-25 16:50)
MEND = 134217728      # gift 134217728: how badly a sheet of the bank foresaw is counted by the share of the error this look mended, so that a second cut into looks counts as one (12-25 16:50)
MIND = 33554432      # gift 33554432: a sixth ear for every sheet of the joined bank: it hears the core's own thought at that look, so what happened can be stamped under what the infant was itself keeping in mind (12-26 22:50)
SCENE = 2097152      # gift 2097152: the bank's fifth ear hears what had been felt when the scene in view came up, and keeps it as long as that scene stays (12-25 16:30)
BOTH = 1073741824      # gift 1073741824: the joined bank does not take the place of the second sheet; the weighing units hear both, each through wires of its own (12-25 16:20)
LEAD = 536870912      # gift 536870912, in place of 1 and 8: where an act leads is learnt (lead.cu)
FOOD = 1 << 31      # gift: the sign of the gifts (12-30): see plain_5.py.  The push takes each sheet's reckoning as it was lived: FT (M T n 16), st[5][..., 16:32] after every look; life.cu does not know this gift
GB = int(os.environ.get('SHEETS') or 16); assert GB in (16, 32, 64, 128); BANK, CB, PB = 268435456, 12, GB * 12; FEET2 = GB > 16; PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); GV = GB + VP      # the joined bank; brains with the first bank (134217728) belong to fast5
SPEC = [(k, tuple(v.shape)) for k, v in F.make('corr', 1).state_dict().items() if k != 'eye'] + [('after.weight', (P, XL)), ('gain.weight', (128, H)), ('back.weight', (3 * H, K * Q + Q)), ('ask.weight', (P, H)), ('wide.weight', (P, XU)), ('eye2.weight', (P, D)), ('read2.weight', (128, Q)), ('past.weight', (P, 17)), ('rest.key', (P,)), ('rest.where', (128,)), ('bind.weight', (P, XU + 17)), ('beat.weight', (3, NX + H)), ('beat.bias', (3,)), ('gate2.weight', (2, H)), ('gate2.bias', (2,)), ('bank.look', (PB, D)), ('bank.near', (PB, D)), ('bank.place', (PB, K)), ('bank.lamp', (PB, 2)), ('bank.sound', (PB, W)), ('bank.past', (PB, 17)), ('bank.rest', (PB,)), ('bank.ear', (5, GB)), ('bank.pace', (2, GB)), ('bank.trust', (1 + GB,)), ('hand.prior', (A, A)), ('hand.pace', (2,)), ('bank.read', (128, Q)), ('bank.mind', (PB, H)), ('bank.mear', (GB,))] + ([('bank.look2', (PB, D)), ('bank.rest2', (PB,)), ('bank.two', (GB,))] if FEET2 else []) + ([('bank.old', (2,))] if GV > 16 else []) + ([('pair.pace', (2, VP)), ('pair.trust', (VP,))] if VP else []); OWN2 = 67108864; ZERO = ('after.weight', 'gain.weight', 'back.weight'); SIZE = sum(math.prod(s) for _, s in SPEC); OFF, _o = {}, 0
for k, s in SPEC: OFF[k] = (_o, _o + math.prod(s), s); _o += math.prod(s)
def one(sd): return torch.cat([(sd[k] if k in sd else sd[k.replace('gate2', 'gate')] if 'gate2' in k else torch.zeros(s)).float().flatten() for k, s in SPEC])      # the afterimage's wires are silent at birth, so every twin is born the same
def bank_born(s, all_ears=False):
    """the joined bank at birth, from dice of its own.  Every sheet has wires (thrown by lot) for five senses: the look (and, silent at birth, the looks of the others standing by), the place, the lamp (one wire for lit, one for dark, as the eye has cells for on and for off), the sound, what had just been felt.  How much each sense counts in a sheet is one dial: open (.88) or nearly shut (.12) by a fair coin, at least one of the first four open; all_ears: all open.  A cell's answers to its senses are multiplied.  Paces of writing and forgetting are spread, too.  All of it is free to change by learning"""
    q = torch.Generator().manual_seed(960000 + int(s)); ear = (torch.rand(GB, 5, generator=q) < .5).float(); none = ear[:, :4].sum(1) == 0; ear[none, torch.randint(0, 4, (int(none.sum()),), generator=q)] = 1.; ear = torch.ones_like(ear) if all_ears else ear; u = lambda *z_: (torch.rand(*z_, generator=q) * 2 - 1) * 3
    return {'bank.look': u(PB, D), 'bank.near': torch.zeros(PB, D), 'bank.place': u(PB, K), 'bank.lamp': u(PB, 2), 'bank.sound': u(PB, W), 'bank.past': u(PB, 17) * .6, 'bank.rest': u(PB) * .5, 'bank.ear': (ear.T * 4 - 2), 'bank.pace': torch.stack([u(GB) * .5 - .5, u(GB) * .8 + .5]), 'bank.trust': torch.cat([torch.tensor([math.log(2.)]), torch.zeros(GB)])}
def mind_born(th, seeds):
    """the sixth ear at birth, or when it is given to a grown brain: wires thrown by lot, every dial nearly shut (.12)"""
    a, b, z = OFF['bank.mind']; c, d, z = OFF['bank.mear']; th[:, c:d] = -2.
    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(990000 + int(s))) * 2 - 1) * 3 / H ** .5).to(DEV)
    return th
def born(seeds):
    th = torch.stack([one(F.make('corr', s).state_dict()) for s in seeds]).to(DEV); a, b, z = OFF['ask.weight']      # its own questions are thrown at birth, from dice of their own, so that every other wire stays the same for the same seed
    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(900000 + int(s))) * 2 - 1) / H ** .5).to(DEV)
    a, b, z = OFF['wide.weight']
    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(910000 + int(s))) * 2 - 1) * .5 / D ** .5).to(DEV)      # half as loud as the wires for the look itself
    for k, r in (('eye2.weight', 1 / D ** .5), ('read2.weight', 1 / Q ** .5), ('past.weight', .25 / D ** .5), ('rest.key', .5 / D ** .5), ('bind.weight', 1 / D ** .5)):
        a, b, z = OFF[k]
        for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(920000 + int(s) + 10000 * len(k))) * 2 - 1) * r).to(DEV)
    for m, s in enumerate(seeds):
        for k_, x_ in bank_born(s).items(): th[m, OFF[k_][0]:OFF[k_][1]] = x_.flatten().to(DEV)
    for m, s in enumerate(seeds): q_ = torch.Generator().manual_seed(970000 + int(s)); a, b, z = OFF['hand.prior']; th[m, a:b] = (.25 + .1 * (torch.rand(16, generator=q_) * 2 - 1)).to(DEV); a, b, z = OFF['hand.pace']; th[m, a:b] = (torch.tensor([0., 3.]) + (torch.rand(2, generator=q_) * 2 - 1)).to(DEV)      # at birth any act may lead anywhere; one try moves the belief about half way and it holds for some twenty seconds, both thrown by lot
    a, b, z = OFF['bank.read']
    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(980000 + int(s))) * 2 - 1) / Q ** .5).to(DEV)      # as loud as the wires for the second sheet
    a, b, z = OFF['beat.weight']; c, d, z = OFF['beat.bias']; th[:, c:d] = torch.tensor([-2., -3., -2.], device=DEV)      # at birth a look counts for its seconds and little more
    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(3000000 + int(s))) * 2 - 1) * .07).to(DEV)
    return th
import math
SHUT = -30.      # the dial of a foot that is not there
PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); NUM = dict(L=D + 1, P=A, A=2, S=W, E=W, N=W, C=1); NAMES = int(os.environ.get('NAMES', 0)); NW = W * NUM['L'] ** 2 * (NAMES > 0); KEEPN = float(os.environ.get('KEEPN', .999)); assert NAMES or not any('C' in x for x in PAT)
WHOLE = (GB > 16 or VP > 0) and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); GV = GB + VP; G1 = GV + WHOLE; PACE0, PACE1, LOUDP = (float(os.environ.get(k, v)) for k, v in (('PACE0', .5), ('PACE1', 3), ('LOUDP', 1)))
MET, AWAKE = int(os.environ.get('MET', 1)), int(os.environ.get('AWAKE', 0)); END = 8 if MET else 4; NC = lambda x: int(x.split('~')[1]) if '~' in x else math.prod(NUM[c] for c in x); PC = [NC(x) for x in PAT]; CUT = [sum(PC[:i]) for i in range(VP + 1)]; O1 = GB + G1 + G1 * A; WIDTH5 = O1 + (GV + (W + Q * CUT[-1] + NW + END if VP else 0) if GV > 16 else 0)      # st[5]: old reckoning | food reckoning | foretellings | how much each voice was heard | the sound before | what lies on the patches
def two(thing): u = thing / (thing.square().sum(-1, keepdim=True) + .01).sqrt(); return (u[..., None] * u[..., None, :]).flatten(-2)      # a look times itself: which colour with which shape (64 cells)
def names(st, look):      # the board read backwards: the sound that came with a touch of a thing that looks so (M n .. 8)
    S = st[5][..., -4 - NW:-4].view(*st[5].shape[:2], W, -1)[..., :D * D]; return torch.einsum('mnwc,mn...c->mn...w', S, two(look))
LETGO, DOOR = float(os.environ.get('LETGO', 0)), float(os.environ.get('DOOR', 3)); LETNUM = [float(x) for x in os.environ.get('LETNUM', '').split(',') if x]      # LETNUM=1.33,.23,.836 : the form without a chosen number, for one brain: how far a new life of childhood misses (squared), how many looks that is worth, how much of the last looks is kept (measured by door3.py)
def belief(p, Fe):      # how much every voice is believed: sheets, patches, the old self as one
    ln = torch.cat([p['bank.trust'][:, None, 1:], p['pair.trust'][:, None]], 2); s = p['bank.trust'][:, None, :1].exp(); return torch.cat([ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]], 2).softmax(2)
def let_go(p, Fe, Pd, felt, did, late):      # -> what is left of the board and of the reckoning (M n 1), and how it has been missing lately
    E = ((belief(p, Fe)[..., None] * Pd).sum(2) * felt[..., D + A:D + 2 * A]).sum(2, keepdim=True); got = felt[..., 16:17]; m = (E - got) ** 2 * did; R_, n_, c_ = late.split(1, -1); L = p['pair.let'][:, None] if 'pair.let' in p else torch.tensor([0., 0., 1 / 64, LETNUM[0], *LETNUM, 1., 0.], device=felt.device)[None, None] if LETNUM else None
    if L is None or L.shape[-1] == 2:      # the first form, two chosen numbers: how much, and from where on
        k, a = (L[..., :1], L[..., 1:]) if L is not None else (LETGO, DOOR); far = m / ((R_ + 4) / (n_ + 2) + .3) * (E > got); g_ = (-k * ((far - a) / 2 + .5).clamp(min=0, max=1)).exp(); return g_.detach(), torch.cat([.95 ** did * R_ + m, .95 ** did * n_ + did, c_], -1).detach()
    # the second form (12-30 05:12), no chosen number: how likely is it that the room has changed, given how far it missed; just so much is let go.  h how often rooms changed in its childhood (one in 64 looks); v how far it misses when all is new, r0 = v; n0 how sure that is at birth, keep how fast "lately" fades: measured for every brain in the rooms of its childhood (door2.py).  Ten numbers a copy: Student's law; nine: Gauss's.  one: only when it is worse than foretold.  add: the evidence of look after look is summed, never below nothing (Page 1954), else every look is judged by itself
    #   a change point reckoned look by look: Adams & MacKay 2007; the short form with one run length: Nassar, Wilson, Heasly & Gold 2010; large surprise as the call to start afresh: Yu & Dayan 2005, Bouret & Sara 2005 (looked up 12-30)
    #   tail: how far it usually misses is itself only known from a few looks, so a big miss is less of a wonder (Student's law with as many degrees as looks it rests on; the exact form of Adams & MacKay for an unknown spread), else Gauss's
    h, v, r0, n0, keep, one, add = (x[..., None] for x in L[..., 2:9].unbind(-1)); s2 = (R_ + r0 * n0) / (n_ + n0); law = lambda nu, s_: torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - .5 * (nu * s_).log() - (nu + 1) / 2 * torch.log1p(m / (nu * s_)); l_ = (law(n0, v) - law(n_ + n0, s2) if L.shape[-1] == 10 else .5 * (s2 / v).log() + m / 2 * (1 / s2 - 1 / v)) * did; l_ = torch.where((one > 0) & (E <= got), l_.clamp(max=0), l_); c_ = torch.where(add > 0, (c_ + l_).clamp(min=0), l_); w_ = (c_ + (h / (1 - h)).log()).sigmoid() * did; left = (1 - w_) * keep ** did
    return (1 - w_).detach(), torch.cat([left * R_ + m, left * n_ + did, c_ * (1 - w_)], -1).detach()
def newborn_sheets(n, dice, feet=None, loud=None):
    """n sheets as thrown at birth, with few feet: 2 or 3 to a sheet, each landing by lot on one of the five senses, with return (twice on the look: two sets of wires, multiplied)"""
    feet = [int(c) for c in (feet or os.environ.get('FEET', '23'))]; loud = float(loud or os.environ.get('LOUD', 2)); q = torch.Generator().manual_seed(960000 + int(dice)); c = n * CB; u = lambda *z_: (torch.rand(*z_, generator=q) * 2 - 1) * 3; ear = torch.zeros(5, n); two = torch.full((n,), SHUT)
    for j in range(n):
        k = feet[int(torch.randint(len(feet), (1,), generator=q))]; pick = torch.randint(5, (k,), generator=q); ear[pick, j] = 1.
        if int((pick == 0).sum()) > 1: two[j] = 4.
    return {'bank.look': u(c, D) * loud, 'bank.near': torch.zeros(c, D), 'bank.place': u(c, K), 'bank.lamp': u(c, 2), 'bank.sound': u(c, W), 'bank.past': u(c, 17) * .6, 'bank.rest': u(c) * .5, 'bank.ear': ear * 4 - 2, 'bank.pace': torch.stack([u(n) * .5 - .5, u(n) * .8 + .5]), 'bank.look2': u(c, D) * loud, 'bank.rest2': u(c) * .5, 'bank.two': two}
def widened(sd, dice=None):
    """a brain with fewer sheets than this program has gets newborn ones beside its own"""
    if GV == 16 or 'bank.trust' not in sd: return sd
    sd = {k: v.float() for k, v in sd.items()}; t = sd['bank.trust']; g = t.numel() - 1; n = GB - g
    if not WHOLE: sd.pop('bank.old', None)
    if 'bank.two' not in sd: sd.update({'bank.look2': torch.zeros(g * CB, D), 'bank.rest2': torch.zeros(g * CB), 'bank.two': torch.full((g,), SHUT)})
    if VP and 'pair.pace' not in sd: sd['pair.pace'], sd['pair.trust'] = torch.tensor([[PACE0], [PACE1]]).expand(2, VP).clone(), t[1:].mean().expand(VP).clone()
    if n <= 0:
        if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3); sd['bank.trust'] = t
        return sd
    for k, v in newborn_sheets(n, os.environ.get('BORN', 1) if dice is None else dice).items(): sd[k] = torch.cat([sd[k], v], 1 if k in ('bank.ear', 'bank.pace') else 0)
    if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3)      # the old sharpness goes on ruling among the grown; the first number of bank.trust is now how sharply food is weighed
    sd['bank.trust'] = torch.cat([t, t[1:].mean().expand(n)])
    if 'bank.mind' in sd: sd['bank.mind'] = torch.cat([sd['bank.mind'], torch.zeros(n * CB, H)])
    if 'bank.mear' in sd: sd['bank.mear'] = torch.cat([sd['bank.mear'], torch.full((n,), SHUT)])
    return sd
def load(files): return torch.stack([one(widened(torch.load(f, weights_only=True, map_location='cpu'))) for f in files]).to(DEV)
def named(th): return {k: th[:, a:b].view(len(th), *s) for k, (a, b, s) in OFF.items()}
def _packing():
    ix, at, n = [], [], 0; full = torch.arange(SIZE); part = lambda k: full[OFF[k][0]:OFF[k][1]].view(OFF[k][2])
    def put(x): nonlocal n; x = x.flatten(); pad = -len(x) % 16; at.append(n); ix.append(f_.pad(x, (0, pad), value=SIZE)); n += len(x) + pad
    def strips(w): r = -w.shape[0] % 16; w = f_.pad(w, (0, 0, 0, r), value=SIZE); return w.view(-1, 16, w.shape[1]).transpose(1, 2)
    pre = part('pre.weight'); pre = torch.cat([pre[:, H:], pre[:, :H], part('after.weight')], 1)
    for w, b in ((part('cell.weight_ih_l0'), 'cell.bias_ih_l0'), (part('cell.weight_hh_l0'), 'cell.bias_hh_l0'), (pre, 'pre.bias'), (part('post.weight'), 'post.bias')): put(strips(w)); put(part(b))
    put(part('gate.weight').T); put(part('gate.bias')); put(strips(part('look.weight'))); put(strips(part('act.0.weight'))); put(part('act.0.bias')); put(part('act.2.weight').T); put(part('act.2.bias')); put(strips(part('ctx.weight'))); put(strips(part('see.weight'))); put(part('see.bias')); put(part('where')); put(strips(part('read.weight')))
    put(part('thing.1.weight').T); put(part('thing.1.bias')); put(part('val.weight')); put(part('val.bias')); put(strips(part('gain.weight'))); put(strips(part('back.weight'))); put(strips(part('ask.weight'))); put(strips(part('wide.weight'))); put(strips(part('eye2.weight'))); put(strips(part('read2.weight'))); put(strips(part('past.weight'))); put(part('rest.key')); put(part('rest.where')); put(strips(part('bind.weight'))); put(part('beat.weight').T); put(part('beat.bias')); put(part('gate2.weight').T); put(part('gate2.bias')); [put(strips(part('bank.' + k))) for k in ('look', 'near', 'place', 'lamp', 'sound', 'past')]; [put(part('bank.' + k)) for k in ('rest', 'ear', 'pace', 'trust')]; put(part('hand.prior')); put(part('hand.pace')); put(strips(part('bank.read'))); return torch.cat(ix).to(DEV), torch.tensor(at, dtype=torch.int32, device=DEV), n
PACK, AT, STRIDE = _packing()
def pack(th): return f_.pad(th, (0, 1)).index_select(1, PACK).contiguous()
def lean(th, con):
    """con (one number a birth): the afterimage reaches the memory with -con of the very wires the scene itself uses, on top of what those births learn for it (12-25 01:45).  The memory is shown each scene against the one just before."""
    if con is None or not bool((con != 0).any()): return th
    a, b, s = OFF['after.weight']; t = th.clone(); t[:, a:b] -= con.view(-1, 1) * named(th)['pre.weight'][:, :, H:H + XL].reshape(len(th), -1); return t
# ---------------------------------------------------------------- living
_q = {h: I.QUAD[h].cpu() for h in (False, True)}; _i = [_q[False], _q[True], I.PERMS.cpu(), torch.where(~R4.OUTP)[0].cpu(), torch.where(R4.OUTP)[0].cpu(), torch.where(~I.PH)[0].cpu(), torch.where(I.PH)[0].cpu()]; _off = [0]
for x in _i: _off.append(_off[-1] + x.numel())
TI = torch.cat([x.flatten() for x in _i]).int().to(DEV); TF = torch.cat([x.flatten() for x in (I.SHAPE, I.SKIN, I.SAY1, I.SAY2, R4.DIRS)]).float().contiguous(); TN = torch.tensor([len(_q[False]), len(_q[True]), len(_i[3]), len(_i[4]), len(_i[5]), len(_i[6]), *_off[1:7]], dtype=torch.int32, device=DEV)
LIFE = rt.build((HERE / 'life.cu').read_text())
def rooms(plan):      # plan: for every birth a dict room -> lives (the same total)  ->  the room of every life
    return torch.cat([torch.cat([torch.full((c,), KINDS.index(k), dtype=torch.uint8) for k, c in sorted(q.items())]) for q in plan]).to(DEV)
def live(th, kinds, seed, flags=RECORD, harm=None, hunger=None, floor=0., T=L, packed=None, opts=None, form=None, con=None, uneven=None, gap=1., span=0., runs=None, meets=None):
    """kinds: M*n uint8.  -> record (X M T n 51, act, log chance, worth, feeling, marks) and per-life sums (right, asked, touched, alive at the end, right where misled, misled, mean wholeness, room), and per look how long until the next and what was felt.  gap: 1 = one look a second (the official exam), .5 = two a second .., -1 = uneven, .25 to 2 s apart, 0 = as reared (uneven: the share of a birth's lives with uneven looks, runs: the share of those in which the looks come in runs of one pace, meets: the share of the changes of a long scene at which a look falls at that very moment); span: a life ends after so many seconds"""
    assert opts is None or not bool((opts < 0).any()), 'life.cu does not know the gift FOOD'; assert GB == 16, 'life.cu knows sixteen sheets'; M = len(th); N = len(kinds); n = N // M; e = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=DEV); w = pack(lean(th, con)) if packed is None else packed; harm = torch.ones(M, device=DEV) if harm is None else harm.float(); hunger = torch.ones(M, len(KINDS), device=DEV) if hunger is None else hunger.expand(M, len(KINDS)).contiguous(); form = torch.zeros(M, 4, dtype=torch.int32, device=DEV) if form is None else form
    rec = flags & RECORD; X = e(M, T, n, NX) if rec else e(1); LP, VAL, RW = [e(M, T, n) if rec else e(1) for _ in range(3)]; a, mk = e(M, T, n, t=torch.uint8), torch.zeros(M, T, n, dtype=torch.uint8, device=DEV); DT, FE = [e(M, T, n) if rec else e(1) for _ in range(2)]; uneven = torch.zeros(M, device=DEV) if uneven is None else uneven.float(); runs, meets = [torch.zeros(M, device=DEV) if q is None else q.float() for q in (runs, meets)]; hand = e(M, T, n, t=torch.uint8) if rec else e(1, t=torch.uint8); end = e(M, n, 8); opts = torch.zeros(M, dtype=torch.int32, device=DEV) if opts is None else opts
    LIFE.life(N, N, n, w, AT, STRIDE, kinds, harm, hunger, floor, flags, seed & 0x7fffffff, FIRM, opts, form, TF, TI, TN, T, uneven, runs, meets, float(gap), float(span), X, a, LP, VAL, RW, mk, hand, end, DT, FE, e(N * (4 * Q * P + 7 * H + 2 * PB + 512 + (2 * GB * Q * CB + (K + 1) * PB if bool(((opts & BANK) > 0).any()) else 0))), block=128); return X, a, LP, VAL, RW, mk, end, hand, DT, FE
# ---------------------------------------------------------------- learning
LEARN = rt.build((HERE / 'learn.cu').read_text(), ('-maxrregcount=160',)); LEADS = rt.build((HERE / 'lead.cu').read_text()); J_ = 38; _four = []
def FOUR():      # the same kernels with rest among the weighed ones
    if not _four: _four.append(rt.build((HERE / 'learn.cu').read_text(), ('-maxrregcount=160', '-DTK=4')))
    return _four[0]
_bank = {}
def BANKS(tk):
    if tk not in _bank: _bank[tk] = rt.build((HERE / 'bank.cu').read_text(), (f'-DTK={tk}', f'-DGB={GB}') + (('-DGIVEN',) if GV > 16 else ()))
    return _bank[tk]
_joint, OLDJOIN = {}, bool(os.environ.get('OLDJOIN'))
def JOINT(tk):
    if tk not in _joint: _joint[tk] = rt.build((HERE / 'joint.cu').read_text(), (f'-DTK={tk}', f'-DGB={GB}') + (('-DTWOFEET',) if FEET2 else ()))
    return _joint[tk]
def ears_of(p, stil, on5): M = len(p['bank.rest']); return [p['bank.' + k].contiguous() for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'ear') + (('look2', 'rest2', 'two') if FEET2 else ())] + [torch.zeros(M, device=DEV) if stil is None else stil.view(M).contiguous(), on5.float().view(M).contiguous()]
def ears_push(p, S, stil, on5):
    """from the sums of joint_bwd (M, 192, 51) to the push on every wire and dial"""
    M = len(S); s = p['bank.ear'].sigmoid(); o1 = s[:, 1].repeat_interleave(CB, 1)[..., None]; tp = p['bank.place'].tanh(); dial = lambda x: x.view(M, GB, CB).sum(2); dp = S[..., 17:20]
    return {'bank.look': S[..., :8], 'bank.near': S[..., 8:16] - S[..., :8], 'bank.rest': torch.zeros_like(p['bank.rest']) if stil is None else S[..., 16], 'bank.place': dp * o1 * (1 - tp ** 2), 'bank.lamp': S[..., 20:22], 'bank.sound': S[..., 22:30], 'bank.past': S[..., 30:47], 'bank.ear': torch.stack([dial(S[..., 47]), dial((dp * (tp - 1)).sum(2)), dial(S[..., 48]), dial(S[..., 49]), dial(S[..., 50]) * on5.float().view(M, 1)], 1) * s * (1 - s)}
def joined(p, Xf, lk, stil, FQ, on5, Y=None, on6=None):
    """what every sheet of the joined bank is asked about every thing in view and (gift 1024) about resting: M, N, K (or 4), PB, each sheet's twelve of length one; and what the way back needs.  on5: births whose fifth ear is there (gift 512)"""
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); op = p['bank.ear'].sigmoid().repeat_interleave(CB, 2); o = [op[:, s:s + 1] for s in range(5)]; tot = lk.view(M, N, K, D).sum(2); li = torch.cat([Xf[..., 33:34], 1 - Xf[..., 33:34]], 2); on5 = on5.float().view(M, 1, 1)
    zl = torch.bmm(lk, tr(p['bank.look'] - p['bank.near'])).view(M, N, K, PB); nr = torch.bmm(tot, tr(p['bank.near'])); zl = zl + nr[:, :, None]; zl = zl if stil is None else torch.cat([zl, (nr + p['bank.rest'][:, None])[:, :, None]], 2); tl = zl.tanh_(); tp, tm, ts, tf = tr(p['bank.place']).tanh(), torch.bmm(li, tr(p['bank.lamp'])).tanh_(), torch.bmm(Xf[..., 24:32], tr(p['bank.sound'])).tanh_(), torch.bmm(FQ, tr(p['bank.past'])).tanh_()
    fl, fp, fm, fs, ff = 1 + o[0][:, :, None] * (tl - 1), 1 + o[1] * (tp - 1), 1 + o[2] * (tm - 1), 1 + o[3] * (ts - 1), 1 + on5 * o[4] * (tf - 1); fp = fp if stil is None else torch.cat([fp, torch.ones_like(fp[:, :1])], 1); base = fm * fs * ff; mi = None if Y is None else (on6.float().view(M, 1, 1) * p['bank.mear'].sigmoid().repeat_interleave(CB, 1)[:, None], torch.bmm(Y, tr(p['bank.mind'])).tanh_()); base = base if mi is None else base * (1 + mi[0] * (mi[1] - 1)); pr = fl * (fp[:, None] * base[:, :, None]); pr = pr if stil is None else torch.cat([pr[:, :, :K], pr[:, :, K:] * stil[..., None]], 2)
    n_ = (pr.view(M, N, -1, GB, CB).square().sum(4) + 1e-4).rsqrt(); return (pr.view(M, N, -1, GB, CB) * n_[..., None]).view(M, N, -1, PB), (o, tot, li, on5, tl, tp, tm, ts, tf, fl, fp, fm, fs, ff, base, n_, mi)
def joined_back(p, Xf, lk, stil, FQ, U, dU, C_, Y=None):
    """the push on every wire and dial of the joined bank from the push on what was asked"""
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); o, tot, li, on5, tl, tp, tm, ts, tf, fl, fp, fm, fs, ff, base, n_, mi = C_; f6 = 1. if mi is None else 1 + mi[0] * (mi[1] - 1); w = lambda x: x.view(M, N, -1, GB, CB); d = ((w(dU) - w(U) * (w(U) * w(dU)).sum(4, keepdim=True)) * n_[..., None]).view(M, N, -1, PB); d = d if stil is None else torch.cat([d[:, :, :K], d[:, :, K:] * stil[..., None]], 2); g = {}
    dpb = d * fl; db = (dpb * fp[:, None]).sum(2); dp = (dpb[:, :, :K] * base[:, :, None]).sum(1); del dpb; dial = lambda x: x.view(M, GB, CB).sum(2); dl = d.mul_(fp[:, None] * base[:, :, None]); e_ = [dial((dl * (tl - 1)).sum((1, 2))), dial((dp * (tp - 1)).sum(1))]
    zl = dl.mul_(o[0][:, :, None]).mul_(1 - tl ** 2); g['bank.look'] = torch.bmm(tr(zl[:, :, :K].reshape(M, N * K, PB)), lk); g['bank.near'] = torch.bmm(tr(zl.sum(2)), tot) - g['bank.look']; g['bank.rest'] = torch.zeros_like(p['bank.rest']) if stil is None else zl[:, :, K].sum(1); g['bank.place'] = tr(dp * o[1] * (1 - tp ** 2))
    for k_, x_, t_, f_, o_, in_ in (('lamp', fs * ff * f6, tm, fm, o[2], li), ('sound', fm * ff * f6, ts, fs, o[3], Xf[..., 24:32]), ('past', fm * fs * f6, tf, ff, on5 * o[4], FQ)): dx = db * x_; e_.append(dial((dx * (t_ - 1)).sum(1)) * (on5[:, 0] if k_ == 'past' else 1.)); g['bank.' + k_] = torch.bmm(tr(dx * o_ * (1 - t_ ** 2)), in_)
    s = p['bank.ear'].sigmoid(); g['bank.ear'] = torch.stack(e_, 1) * s * (1 - s)
    if mi is not None: dx = db * (fm * fs * ff); s = p['bank.mear'].sigmoid(); g['bank.mear'] = dial((dx * (mi[1] - 1)).sum(1)) * (mi[0].amax((1, 2)) > 0)[:, None] * s * (1 - s); dx = dx * mi[0] * (1 - mi[1] ** 2); g['bank.mind'] = torch.bmm(tr(dx), Y); g['Y'] = torch.bmm(dx, p['bank.mind'])
    return g
def scene_of(X, sc):
    """what had been felt when the scene in view came up (births with gift 2097152), or since the last look: M, T*b, 17"""
    M, T, b, _ = X.shape; f = X[..., 34:51]; ch = torch.ones(M, T, b, dtype=torch.bool, device=DEV); ch[:, 1:] = (X[:, 1:, :, :24] != X[:, :-1, :, :24]).any(3) | (X[:, 1:, :, 33] != X[:, :-1, :, 33]); at = torch.where(ch, torch.arange(T, device=DEV).view(1, T, 1), 0).cummax(1)[0]; return torch.where(sc.view(M, 1, 1, 1), f.gather(1, at[..., None].expand(M, T, b, 17)), f).reshape(M, T * b, 17)
def stamps(U, X, stil):
    """the key under which what was done a beat ago is written: the very one under which it was asked; and which row that was"""
    M, T, b, _ = X.shape; e = X[..., 42:46].clone(); e[..., 3:] *= 0. if stil is None else stil[..., None]; e = e[..., :U.shape[2]]; e[:, 0] = 0.; was = torch.zeros(M, T, b, *U.shape[2:], device=DEV); was[:, 1:] = U.view(M, T, b, *U.shape[2:])[:, :-1]; return (was * e[..., None]).sum(3).view(M, T * b, PB), e
def stamps_back(dS, e, dU):
    M, T, b, r = e.shape; dU.view(M, T, b, r, PB)[:, :-1] += dS.view(M, T, b, PB)[:, 1:, :, None] * e[:, 1:, ..., None]
def env_of(Xf): return torch.cat([Xf[..., 33:34], Xf[..., 24:32]], 2)      # the lamp and the sound
def ask_of(p, Xf, lk, Vw, wd, eye='look.weight', more=None):
    """what is asked of the memory about every thing in view: its look, and for births with gift 64 the setting it stands in"""
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); Vb, Vp, Vs = Vw[..., :D], Vw[..., D:D + K], Vw[..., D + K:]; tot = lk.view(M, N, K, D).sum(2)
    z = torch.bmm(lk, tr(p[eye] - Vb)).view(M, N, K, P) + (torch.bmm(tot, tr(Vb)) + torch.bmm(env_of(Xf), tr(Vs)))[:, :, None] + tr(Vp)[:, None]; z = z if more is None else z + more[:, :, None]; return torch.where(wd[..., None], torch.tanh(z), z).view(M, N * K, P)
def ask_back(Xf, lk, KY, dKY, wd):
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); d = dKY.view(M, N * K, P); d = torch.where(wd, d * (1 - KY.view(M, N * K, P) ** 2), d); gl = torch.bmm(tr(d), lk); d = d.view(M, N, K, P); ds = d.sum(2); tot = lk.view(M, N, K, D).sum(2)
    return gl, torch.cat([torch.bmm(tr(ds), tot) - gl, tr(d.sum(1)), torch.bmm(tr(ds), env_of(Xf))], 2) * wd
def setting(X):
    """the setting in which the thing touched a beat ago stood: M, T*b, XU (nought when nothing was touched)"""
    M, T, b, _ = X.shape; was = torch.zeros_like(X[..., :34]); was[:, 1:] = X[:, :-1, :, :34]; e = X[..., 42:45]; on = e.sum(3, keepdim=True); l = was[..., :24].view(M, T, b, K, D)
    return torch.cat([(l.sum(3) - (l * e[..., None]).sum(3)) * on, e, was[..., 33:34] * on, was[..., 24:32] * on], 3).view(M, T * b, XU)
def turned(p, Xf, lk, B, FQ, stil):
    """gift 8192: by how much every thing's key is turned by its setting and by what was just felt: M, N, K (or 4), P"""
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); Vb, Vp, Vs, Vf = B[..., :D], B[..., D:D + K], B[..., D + K:XU], B[..., XU:]; tot = lk.view(M, N, K, D).sum(2); base = torch.bmm(tot, tr(Vb)) + torch.bmm(env_of(Xf), tr(Vs)) + torch.bmm(FQ, tr(Vf)); m = base[:, :, None] + tr(Vp)[:, None] - torch.bmm(lk, tr(Vb)).view(M, N, K, P); return m if stil is None else torch.cat([m, base[:, :, None]], 2)
def turned_back(Xf, lk, dM, FQ):
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); th, ds = dM[:, :, :K], dM.sum(2); tot = lk.view(M, N, K, D).sum(2); return torch.cat([torch.bmm(tr(ds), tot) - torch.bmm(tr(th.reshape(M, N * K, P)), lk), tr(th.sum(1)), torch.bmm(tr(ds), env_of(Xf)), torch.bmm(tr(ds), FQ)], 2)
def ask2(p, Xf, lk, V, more, stil, tn=None):
    """what is asked of the second sheet: every thing in view in its setting, and for births with gift 1024 (any of them: then four rows a beat) what came of resting in a scene like this"""
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); Vb, Vp, Vs = V[..., :D], V[..., D:D + K], V[..., D + K:]; tot = lk.view(M, N, K, D).sum(2); base = torch.bmm(tot, tr(Vb)) + torch.bmm(env_of(Xf), tr(Vs)) + more; z = torch.bmm(lk, tr(p['eye2.weight'] - Vb)).view(M, N, K, P) + base[:, :, None] + tr(Vp)[:, None]
    if stil is not None: z = torch.cat([z, (base + p['rest.key'][:, None])[:, :, None]], 2)
    u = None
    if tn is not None: u = torch.bmm(lk, tr(p['eye2.weight'])).view(M, N, K, P); u = u if stil is None else torch.cat([u, p['rest.key'][:, None, None].expand(M, N, 1, P)], 2); z = z + u * tn
    z = torch.tanh(z); z = (z if stil is None else torch.cat([z[:, :, :K], z[:, :, K:] * stil[..., None]], 2)).reshape(M, -1, P); return z if tn is None else (z, u)
def ask2_back(Xf, lk, KY, dKY, FQ, stil, tn=None, u=None):
    M, N = Xf.shape[:2]; tr = lambda x: x.transpose(1, 2); d = (dKY.view(KY.shape) * (1 - KY ** 2)).view(M, N, -1, P)
    if stil is not None: d = torch.cat([d[:, :, :K], d[:, :, K:] * stil[..., None]], 2)
    th, ds = d[:, :, :K], d.sum(2); gl = torch.bmm(tr(th.reshape(M, N * K, P)), lk); tot = lk.view(M, N, K, D).sum(2); gw = torch.cat([torch.bmm(tr(ds), tot) - gl, tr(th.sum(1)), torch.bmm(tr(ds), env_of(Xf))], 2)
    if tn is None: return gl, gw, torch.bmm(tr(ds), FQ), None if stil is None else d[:, :, K].sum(1), None
    dt_ = d * tn; return gl + torch.bmm(tr(dt_[:, :, :K].reshape(M, N * K, P)), lk), gw, torch.bmm(tr(ds), FQ), None if stil is None else (d[:, :, K] + dt_[:, :, K]).sum(1), turned_back(Xf, lk, d * u, FQ)
def setting2(X, stil):
    """the setting of what was done a beat ago, a touch or (gift 1024) a rest"""
    C = setting(X)
    if stil is None: return C
    M, T, b, _ = X.shape; was = torch.zeros_like(X[..., :34]); was[:, 1:] = X[:, :-1, :, :34]; r = X[..., 45:46] * stil[..., None]; return C + (torch.cat([was[..., :24].view(M, T, b, K, D).sum(3), torch.zeros_like(was[..., :K]), was[..., 33:34], was[..., 24:32]], 3) * r).view(M, T * b, XU)
def before(X, stil=None):
    """what had just been felt when the thing touched a beat ago was reached: M, T*b, 17 (nought when nothing was touched)"""
    M, T, b, _ = X.shape; was = torch.zeros_like(X[..., 34:51]); was[:, 1:] = X[:, :-1, :, 34:51]; return (was * (X[..., 42:45].sum(3, keepdim=True) + (0. if stil is None else X[..., 45:46] * stil[..., None]))).view(M, T * b, 17)
def gone(DT, opts):
    """the time gone by since the look before, for births that live by time (gift 2048); 1 for all others.  -> for what is kept, for how firmly is written (below 0 for births with gift 16384, whose writes are divided by the size of the stamp)"""
    el = torch.ones_like(DT); el[:, 1:] = DT[:, :-1]; one = torch.ones_like(el); t = ((opts & TIME) > 0).view(-1, 1, 1); return torch.where(t, el, one), torch.where(t & ((opts & TRACE) == 0).view(-1, 1, 1), el, one) * torch.where((opts & ONCE) > 0, -1., 1.).view(-1, 1, 1)
FOLDS = {}
def fold(y, u):      # a product of senses laid onto few cells: every one of its cells goes to a cell drawn by lot with a sign drawn by lot (always the same lots); as long afterwards as before
    if y not in FOLDS: x, _, w_ = y.partition('~'); tot = math.prod(NUM[c] for c in x); q = torch.Generator().manual_seed(sum(ord(c) * 31 ** i for i, c in enumerate(y))); F_ = torch.zeros(tot, int(w_)); F_[torch.arange(tot), torch.randint(0, int(w_), (tot,), generator=q)] = torch.randint(0, 2, (tot,), generator=q).float() * 2 - 1; FOLDS[y] = F_.to(DEV)
    v = u @ FOLDS[y].to(u.dtype); return v * ((u.square().sum(-1, keepdim=True) + 1e-9) / (v.square().sum(-1, keepdim=True) + 1e-9)).sqrt()
def board(JL, X, tau, pace, EL, left):
    """what the patches answer (M N TK Q).  JL (M N 2+Q): the two gates and the thought after an act, before their curves; X (M T b NX): what was seen and felt; tau (M T b VP): how much each patch was heard; left (M T b): what was left of the board at this look when something sure had failed (1: nothing was let go)"""
    assert not any('C' in x for x in PAT), 'learning with the sense of being called is not written yet'; M, T, b = X.shape[:3]; X = X.transpose(1, 2).float(); t_ = lambda x: x.view(M, T, b, -1).transpose(1, 2); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); back = lambda x, k: torch.cat([torch.zeros_like(x[:, :, :k]), x[:, :, :-k]], 2)
    snd, lam, felt = X[..., 24:32], X[..., 33:34], X[..., 34:51]; rest = felt[..., D + K:D + K + 1]; s1 = unit(back(snd, 1)); lt = back(lam, 1); touch = dict(L=torch.cat([unit(felt[..., :D]), rest], -1), P=torch.cat([felt[..., D:D + K], rest], -1), A=torch.cat([lt, 1 - lt], -1), S=s1, E=back(s1, 1), N=unit(snd))
    z = torch.zeros(M, b, T, 1, device=X.device); lk = torch.cat([unit(X[..., :24].reshape(M, b, T, K, D)), torch.zeros(M, b, T, K, 1, device=X.device)], -1); ask = dict(L=torch.cat([lk, f_.one_hot(torch.tensor([D]), D + 1).float().to(X.device).expand(M, b, T, 1, D + 1)], 3), P=torch.eye(A, device=X.device).expand(M, b, T, A, A), A=torch.cat([lam, 1 - lam], -1), S=unit(snd), E=s1, N=unit(snd))
    TT = {c: touch[c] @ touch[c].transpose(2, 3) for c in touch}; TA = {c: torch.einsum('mbtkc,mbsc->mbtks', ask[c], touch[c]) if ask[c].dim() == 5 else (ask[c] @ touch[c].transpose(2, 3))[:, :, :, None] for c in ask}      # who was how like whom: a touch later by a touch before, a question by a touch before
    lg, post = t_(JL[..., :2]), torch.tanh(t_(JL[..., 2:])); on = t_(EL.reshape(M, T * b, 1)); go = left.transpose(1, 2)[..., None].clamp(min=1e-30).log(); out = 0.; low = torch.ones(T, T, device=X.device).tril()
    for v, y in enumerate(PAT):
        x, _, w_ = y.partition('~'); G, H_ = 1., 1.
        if w_:      # a folded voice: its cells laid out
            five = lambda z_: z_ if z_.dim() == 5 else z_[:, :, :, None]; u, a = touch[x[0]], five(ask[x[0]])
            for c in x[1:]: u = (u[..., None] * touch[c][..., None, :]).flatten(-2); a = (a[..., None] * five(ask[c])[..., None, :]).flatten(-2)
            u, a = fold(y, u), fold(y, a); G, H_ = u @ u.transpose(2, 3), torch.einsum('mbtkc,mbsc->mbtks', a, u)
        else:
            for c in x: G, H_ = G * TT[c], H_ * TA[c]
        ck = (f_.logsigmoid(lg[..., 1:] + pace[:, 1, v].view(M, 1, 1, 1)) * on + go).cumsum(2); w = 2 * (1 - (on * f_.logsigmoid(-lg[..., :1] - pace[:, 0, v].view(M, 1, 1, 1))).exp()); fade = (ck - ck.transpose(2, 3))      # fade[t, s]: what is left at t of what was laid at s
        before_ = (torch.cat([torch.zeros_like(fade[:, :, :1]), fade[:, :, :-1]], 2) + go).clamp(max=0).exp() * low.tril(-1); e = torch.linalg.solve_triangular(torch.eye(T, device=X.device) + before_ * w.transpose(2, 3) * G, post, upper=False, unitriangular=True)
        out = out + tau[..., v].transpose(1, 2)[..., None, None] * ((fade.clamp(max=0).exp() * low * w.transpose(2, 3))[:, :, :, None] * H_ @ e[:, :, None])
    return (out * 3 ** .5 * LOUDP).transpose(1, 2).reshape(M, T * b, K + 1, Q)
def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, opts, clip=.2, con=None, cnt=None, FT=None):
    """one part of the lives (M T b): the push on every weight, one row a birth.  mk: uint8, bit 0 = alive; R: what was felt; EL, EW: gone(..)"""
    EL, EW = EL.contiguous(), EW.contiguous(); assert FT is not None or not bool((opts < 0).any()), 'births with the gift FOOD must bring FT'
    M, T, b = a.shape; N = T * b; p = named(th); e = lambda *s: torch.empty(*s, device=DEV); tr = lambda x: x.transpose(1, 2); H3 = 3 * H; has = ((opts & GAINS) > 0).view(M, 1, 1)
    Xf = X.view(M, N, NX); bw = p['beat.weight']; EC = e(M, T, b, 7); XW = torch.baddbmm(torch.cat([p['cell.bias_ih_l0'], p['beat.bias']], 1)[:, None], Xf, tr(torch.cat([p['cell.weight_ih_l0'], bw[:, :, :NX]], 1))); HS, HA, SV = e(M, T + 1, b, H), e(M, T, b, H), e(M, T, b, 4 * H); HS[:, 0] = 0; Wh, bh, hw = tr(torch.cat([p['cell.weight_hh_l0'], bw[:, :, NX:]], 1)).contiguous(), f_.pad(p['cell.bias_hh_l0'], (0, 3))[:, None], e(M, b, H3 + 3)
    tell = torch.cat([((opts & BACK) > 0).float().view(M, 1, 1).expand(M, 1, K * Q), ((opts & ASK) > 0).float().view(M, 1, 1).expand(M, 1, Q)], 2); asks = ((opts & ASK) > 0).float().view(M, 1, 1); turns = bool(((opts & (BACK | ASK)) > 0).any()); assert not (turns and bool(((EL != 1) | (EW != 1)).any())), 'gifts 16 and 32 know nothing of time or of 16384'; J2 = J_ + P      # turns: core and sheet must take turns, for the core hears what the sheet recalls
    if not turns:
        for t in range(T): torch.baddbmm(bh, HS[:, t], Wh, out=hw); LEARN.cell_fwd(M * b * H, M, b, T, t, XW, hw, HS, HA, SV, EL, EC, opts, block=H)
        del XW; Y = HA.view(M, N, H)      # HA: what is thought at every look; HS: what stays of it and is handed on
    evs = bool(((opts & EVENT) > 0).any()); tw = (((opts & EVENT) > 0) & ((opts & TIME) > 0) & ((opts & TRACE) == 0)).view(M, 1, 1)
    if evs: assert not turns; EL = EC[..., 1].contiguous(); EW = torch.where(tw, EC[..., 2] * EW.sign(), EW).contiguous()      # from here on the time the sheets count
    dE, dE2 = e(M, N, 2), None
    pw = p['pre.weight']; Wy = torch.cat([pw[:, :, :H], p['gate.weight'], p['post.weight']], 1); Wx = torch.cat([pw[:, :, H:], named(lean(th, con))['after.weight']], 2); bias = torch.cat([p['pre.bias'], p['gate.bias'], p['post.bias']], 1); Xa = torch.cat([Xf, last.view(M, N, XL)], 2)
    lk = Xf[..., :24].reshape(M, N * K, D); wd, sm = ((opts & WIDE) > 0).view(M, 1, 1), ((opts & SAME) > 0).view(M, 1, 1); Vw = p['wide.weight'] * wd; KY = ask_of(p, Xf, lk, Vw, wd) if bool(wd.any()) else torch.bmm(lk, tr(p['look.weight'])); q, SS, E = e(M, N, K, Q), e(M, b, T, Q, P), e(M, N, Q); JX = torch.bmm(Xa, tr(Wx))
    if bool(sm.any()): FL_, CX = Xf[..., 34:42] * sm, setting(X) * sm; JX += torch.bmm(FL_, tr(p['look.weight'])) + torch.bmm(CX, tr(Vw))
    if not turns: J = torch.baddbmm(bias[:, None], Y, tr(Wy)); J[..., :P] += JX; LEARN.sheet_fwd(M * b, M, b, T, J, KY, q, SS, E, EL, EW, opts, block=128)
    else:
        J, S_, RQ, WR, Wy2, JX = e(T, M, b, J2), torch.zeros(M, b, Q * P, device=DEV), torch.zeros(M, T, b, K * Q + Q, device=DEV), (p['back.weight'] * tell).contiguous(), torch.cat([Wy, p['ask.weight'] * asks], 1), JX.view(M, T, b, P); WyT, bias2 = tr(Wy2).contiguous(), f_.pad(bias, (0, P))[:, None]; WRt, XWt = tr(WR).contiguous(), XW.view(M, T, b, H3 + 3)
        for t in range(T):
            torch.baddbmm(bh, HS[:, t], Wh, out=hw)
            if t: XWt[:, t, :, :H3].baddbmm_(RQ[:, t], WRt)
            LEARN.cell_fwd(M * b * H, M, b, T, t, XW, hw, HS, HA, SV, EL, EC, opts, block=H); torch.baddbmm(bias2, HS[:, t + 1], WyT, out=J[t]); J[t][..., :P] += JX[:, t]; LEARN.turn_fwd(M * b, M, b, T, t, J[t], KY, S_, q, SS, E, RQ, block=128)
        del XW, XWt; Y = HS[:, 1:].reshape(M, N, H)
    two = ((opts & TWO) > 0).view(M, 1, 1); has2 = bool(two.any())
    if has2:      # the sheet of what happened: same content and gates, keys of its own
        assert not turns; e2, r2, V2 = p['eye2.weight'], p['read2.weight'] * two, p['wide.weight'] * two; stil = ((opts & STILL) > 0).float().view(M, 1, 1); stil = stil if bool(stil.any()) else None; TK, LN2 = (K, LEARN) if stil is None else (K + 1, FOUR()); F2, C2 = Xf[..., 34:42], setting2(X, stil); pa = ((opts & PAST) > 0).view(M, 1, 1); pa2 = pa & ((opts & BANK) == 0).view(M, 1, 1); V3, FQ, FS = p['past.weight'] * pa2, Xf[..., 34:51], before(X, stil); bd = ((opts & BIND) > 0).view(M, 1, 1); binds = bool((bd & two).any()); B2 = p['bind.weight'] * bd * two; tn = turned(p, Xf, lk, B2, FQ, stil) if binds else None; KY2 = ask2(p, Xf, lk, V2, torch.bmm(FQ, tr(V3)), stil, tn); KY2, u2 = KY2 if binds else (KY2, None); us = torch.bmm(F2, tr(e2)) + (0. if stil is None else Xf[..., 45:46] * stil * p['rest.key'][:, None]); CB = torch.cat([C2, FS], 2) if binds else None; ts = torch.bmm(CB, tr(B2)) if binds else None; J2_ = torch.cat([(us * (1 + ts) if binds else us) + torch.bmm(C2, tr(V2)) + torch.bmm(FS, tr(V3)), J[..., P:]], 2); q2, SS2, EE2 = e(M, N, TK, Q), e(M, b, T, Q, P), e(M, N, Q); own2 = ((opts & OWN2) > 0).view(M, 1, 1); own2 = own2 if bool(own2.any()) else None
        if own2 is not None: J2_[..., P:P + 2] = torch.where(own2, torch.baddbmm(p['gate2.bias'][:, None], Y, tr(p['gate2.weight'])), J2_[..., P:P + 2])      # gates of its own
        LN2.sheet_fwd(M * b, M, b, T, J2_, KY2, q2, SS2, EE2, EL, EW, opts, block=128)
        bk = ((opts & BANK) > 0).view(M, 1, 1); bo = ((opts & BOTH) > 0).view(M, 1, 1) & bk; bk = bk if bool(bk.any()) else None; r3 = p['bank.read'] * bo if bool(bo.any()) else None
        if bk is not None:
            FB = scene_of(X, (opts & SCENE) > 0) if bool(((opts & SCENE) > 0).any()) else FQ
            on6 = (opts & MIND) > 0; six = bool(on6.any()); oldj = OLDJOIN or six
            assert not (oldj and FEET2), 'the sixth ear and more sheets do not know each other yet'
            if oldj: UB, CJ = joined(p, Xf, lk, stil, FB, pa, *((Y, on6) if six else ())); KB = UB.contiguous(); SB_, met = stamps(UB, X, stil); JB = torch.cat([SB_, J[..., P:]], 2); dd = met.sum(3).view(M, N).contiguous()
            else: sf, ears = (NX if FB is FQ else 17), ears_of(p, stil, pa); KB, JB, dd = e(M, N, TK, PB), e(M, N, PB + 2 + Q), e(M, N); JOINT(TK).joint_fwd(M * b * PB, M, b, T, X, FB, sf, J, J_, *ears, KB, JB, dd, block=192)
            qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB) if FT is None else FT[..., :GB].reshape(M, N, GB).float().contiguous().clone(); pc, tu = p['bank.pace'].contiguous(), p['bank.trust'].contiguous(); BK = BANKS(TK); nb_ = (M * b + 128 // GB - 1) // (128 // GB) * 128; BK.bank_fwd(nb_, M, b, T, JB, KB, pc, tu, dd, qb, SB, LR, EL, EW, opts, block=128)
            if VP: JL, PL = J[..., P:].detach().clone().requires_grad_(), p['pair.pace'].detach().clone().requires_grad_()
            if VP:
                with torch.enable_grad(): BO = board(JL, X, FT[..., GB:GV].float(), PL, EL, FT[..., GV].float())
                qb = qb + BO.detach()
            q2 = torch.where((bk & ~bo)[..., None], qb, q2)
    YS = torch.cat([Y, Xf[..., 24:32]], 2); z8 = p['ctx.weight'].new_zeros(M, 129, W); Wz = torch.cat([p['ctx.weight'], torch.cat([torch.cat([p['act.0.weight'], p['val.weight'], p['gain.weight'] * has], 1), torch.cat([z8, z8[:, :128]], 1)], 2)], 1); bz = torch.cat([z8[:, :128, 0], p['act.0.bias'], p['val.bias'], z8[:, :128, 0]], 1); ZU = torch.baddbmm(bz[:, None], YS, tr(Wz)); LQ = torch.cat([lk, q.view(M, N * K, Q)], 2); Wk = torch.cat([p['see.weight'], p['read.weight']], 2); ZK = torch.baddbmm(p['see.bias'][:, None], LQ, tr(Wk)); ZK = ZK if not has2 else ZK.baddbmm_(q2.view(M, N * K, Q), tr(r2)) if stil is None else torch.cat([ZK.view(M, N, K, 128), p['see.bias'][:, None, None].expand(M, N, 1, 128)], 2).view(M, N * TK, 128).baddbmm_(q2.view(M, N * TK, Q), tr(r2)); ZK = ZK.baddbmm_(qb.view(M, N * TK, Q), tr(r3)) if has2 and bk is not None and r3 is not None else ZK; cnt = (mk & 1).sum((1, 2)).float() if cnt is None else cnt
    TK, LN2, stil = (TK, LN2, stil) if has2 else (K, LEARN, None); DZU, DZK, DO = e(M, N, 385), e(M, N * TK, 128), e(M, N, 2 * TK + 8); ld_ = (opts & LEAD) > 0; lds = bool(ld_.any()); LD, DLD = (e(M, N, 16), torch.zeros(M, N, 16, device=DEV)) if lds else (e(1), e(1)); sh_ = ((opts & LEAD) > 0) & ((opts & UNSURE) > 0); L0, RK = torch.where(sh_.view(M, 1, 1), p['hand.prior'].softmax(2), p['hand.prior']).contiguous(), p['hand.pace'].contiguous(); lds and LEADS.lead_fwd(M * b, M, b, T, X, EL, L0, RK, LD, block=128); LN2.top(M * N * 128, M * N, N, ZU, ZK, (p['where'] if stil is None else torch.cat([p['where'], p['rest.where'][:, None]], 1)).contiguous(), p['thing.1.weight'].contiguous(), p['thing.1.bias'].contiguous(), p['act.2.weight'].contiguous(), p['act.2.bias'].contiguous(), hand, a, lp0, adv, ret, R, mk, cnt, clip, FIRM, DZU, DZK, DO, ((opts & STILL) > 0).int() + 2 * ld_.int(), LD, DLD, block=128)
    g = {}; g['hand.prior'], g['hand.pace'] = torch.zeros_like(p['hand.prior']), torch.zeros_like(p['hand.pace'])
    if lds: GL = e(M, b, 18); LEADS.lead_bwd(M * b, M, b, T, X, EL, L0, RK, LD, DLD, GL, block=128); GL = GL.sum(1) * ld_.view(M, 1); gl_ = GL[:, :16].view(M, A, A); g['hand.prior'], g['hand.pace'] = torch.where(sh_.view(M, 1, 1), L0 * (gl_ - (L0 * gl_).sum(2, keepdim=True)), gl_), GL[:, 16:]; del LD, DLD
    gz = torch.bmm(tr(DZU), YS); g['ctx.weight'], g['act.0.weight'], g['val.weight'] = gz[:, :128], gz[:, 128:256, :H], gz[:, 256:257, :H]; g['gain.weight'] = gz[:, 257:, :H] * has; sz = DZU.sum(1); g['act.0.bias'], g['val.bias'] = sz[:, 128:256], sz[:, 256:257]; DZ3 = DZK if stil is None else DZK.view(M, N, TK, 128)[:, :, :K].reshape(M, N * K, 128); gk = torch.bmm(tr(DZ3), LQ); g['see.weight'], g['read.weight'] = gk[:, :, :D], gk[:, :, D:]; gw_ = DZK.view(M, N, TK, 128).sum(1); g['where'], g['see.bias'] = gw_[:, :K], gw_.sum(1); g['rest.where'] = torch.zeros_like(p['rest.where']) if stil is None else gw_[:, K]; g['rest.key'] = torch.zeros_like(p['rest.key'])
    dt = DO[..., :2 * TK].reshape(M, N * TK, 2); g['thing.1.weight'] = torch.bmm(tr(dt), ZK); g['thing.1.bias'] = dt.sum(1); da = DO[..., 2 * TK:]; g['act.2.weight'] = torch.bmm(tr(da), ZU[..., 128:256]); g['act.2.bias'] = da.sum(1); dY = torch.bmm(DZU, Wz[..., :H]); dq = torch.bmm(DZ3, p['read.weight'])
    if has2: g['read2.weight'] = torch.bmm(tr(DZK), q2.view(M, N * TK, Q)) * two; dq2 = torch.bmm(DZK, r2); dJ2, dKY2 = e(M, N, J_), e(M, N, TK, P); LN2.sheet_bwd(M * b, M, b, T, J2_, KY2, SS2, EE2, dq2 if bk is None else dq2 * ~(bk & ~bo), dJ2, dKY2, EL, EW, dE2 := e(M, N, 2), opts, block=128); del SS2, EE2; dG = dJ2[..., P:P + 2] * own2 if own2 is not None else None; g['gate2.weight'], g['gate2.bias'] = (torch.bmm(tr(dG), Y), dG.sum(1)) if own2 is not None else (torch.zeros_like(p['gate2.weight']), torch.zeros_like(p['gate2.bias'])); dY = dY if own2 is None else dY.baddbmm_(dG, p['gate2.weight']); dJ2[..., P:P + 2] *= 1. if own2 is None else ~own2; ge, gw, gp, gr_, gb_ = ask2_back(Xf, lk, KY2, dKY2, FQ, stil, tn, u2); dp = dJ2[..., :P]; du = dp * (1 + ts) if binds else dp; g['rest.key'] = g['rest.key'] if stil is None else (gr_ + (du * Xf[..., 45:46]).sum(1)) * stil[:, 0] * two[:, 0]; g['bind.weight'] = (gb_ + torch.bmm(tr(dp * us), CB)) * bd * two if binds else torch.zeros_like(p['bind.weight']); g['eye2.weight'] = (ge + torch.bmm(tr(du), F2)) * two; G2 = (gw + torch.bmm(tr(dJ2[..., :P]), C2)) * two; g['past.weight'] = (gp + torch.bmm(tr(dJ2[..., :P]), FS)) * two * pa2
    for k_ in p:
        if k_.startswith(('bank.', 'pair.')): g[k_] = torch.zeros_like(p[k_])
    if has2 and bk is not None: dJB, dKB, dGB, dWB = e(M, N, PB + 2 + Q), e(M, N, TK, PB), e(M, N, GB, 2), e(M, N, 2 * GB); BK.bank_bwd(nb_, M, b, T, JB, KB, pc, tu, SB, LR, (dq2 if r3 is None else torch.where(bo, torch.bmm(DZK, r3), dq2)) * bk, dJB, dKB, dGB, dWB, EL, EW, opts, block=128); del SB; dJB[..., PB:PB + 2] = dGB.sum(2); on_ = bk.float()
    if VP: torch.autograd.backward(BO, ((dq2 if r3 is None else torch.where(bo, torch.bmm(DZK, r3), dq2)) * bk).view(M, N, TK, Q)); dJB[..., PB:] += JL.grad; g['pair.pace'] = PL.grad; del BO
    if has2 and bk is not None:
        if oldj:
            stamps_back(dJB[..., :PB], met, dKB); gj = joined_back(p, Xf, lk, stil, FB, UB, dKB, CJ, Y); del UB, CJ
            if six: dY = dY + gj.pop('Y') * on_.view(M, 1, 1)
        else: GJ = e(M, b, PB, 61 if FEET2 else 51); JOINT(TK).joint_bwd(M * b * PB, M, b, T, X, FB, sf, *ears, dKB, dJB, GJ, block=192); GJ = GJ.sum(1); gj = ears_push(p, GJ[..., :51], stil, pa); s2_ = p['bank.two'].sigmoid() if FEET2 else None; gj.update({'bank.look2': GJ[..., 51:59], 'bank.rest2': torch.zeros_like(p['bank.rest2']) if stil is None else GJ[..., 59], 'bank.two': GJ[..., 60].view(M, GB, PB // GB).sum(2) * s2_ * (1 - s2_)} if FEET2 else {}); del GJ
        g.update({k_: x_ * on_.view(M, *[1] * (x_.dim() - 1)) for k_, x_ in gj.items()}); del KB, dKB, JB; g['bank.pace'] = tr(dGB.sum(1)) * on_; g['bank.trust'] = torch.cat([dWB[..., GB:].sum((1, 2))[:, None], dWB[..., :GB].sum(1)], 1) * on_[:, 0]; g['bank.read'] = torch.zeros_like(p['bank.read']) if r3 is None else torch.bmm(tr(DZK), qb.view(M, N * TK, Q)) * bo
    if not has2: g['gate2.weight'], g['gate2.bias'] = torch.zeros_like(p['gate2.weight']), torch.zeros_like(p['gate2.bias']); g['bind.weight'] = torch.zeros_like(p['bind.weight']); g['read2.weight'], g['eye2.weight'], G2 = torch.zeros_like(p['read2.weight']), torch.zeros_like(p['eye2.weight']), 0.; g['past.weight'] = torch.zeros_like(p['past.weight'])
    del ZU, ZK, DZU, DZK, DZ3, YS
    DD = e(M, T, b, 4 * H + 3); DD[..., 4 * H + 1:] = 0.; cr, gs = torch.zeros(M, b, H, device=DEV), e(M, b, H); Wb = torch.cat([p['cell.weight_hh_l0'], bw[:, :, NX:]], 1).contiguous(); dKY = e(M, N, K, P)
    if not turns: dJ = e(M, N, J_); LEARN.sheet_bwd(M * b, M, b, T, J, KY, SS, E, dq, dJ, dKY, EL, EW, dE, opts, block=128); dE = dE if dE2 is None else dE + dE2 * two; s_ = EC[..., 4:6]; DD[..., 4 * H + 1:] = torch.stack([dE[..., 0], dE[..., 1] * tw[..., 0]], 2).view(M, T, b, 2) * s_ * (1 - s_) * EC[..., 6:] if evs else 0.; dJ[..., P:] += dJ2[..., P:] * two if has2 else 0.; dJ[..., P:] += dJB[..., PB:] * bk if has2 and bk is not None else 0.; dY.baddbmm_(dJ, Wy); del SS
    else:
        dJ, B_, dR, Wcrz, dYt = e(T, M, b, J2), torch.zeros(M, b, Q * P, device=DEV), torch.zeros(M, b, K * Q + Q, device=DEV), torch.cat([WR[:, 2 * H:], WR[:, :2 * H]], 1), dY.view(M, T, b, H)
        for t in reversed(range(T)):
            LEARN.turn_bwd(M * b, M, b, T, t, J[t], KY, SS, E, dq, dR, B_, dJ[t], dKY, block=128); dYt[:, t].baddbmm_(dJ[t], Wy2); LEARN.cell_bwd(M * b * H, M, b, T, t, HS, SV, dY, cr, gs, DD, EC, opts, block=H)
            if t: torch.baddbmm(gs, DD[:, t, :, H:], Wb, out=cr); torch.bmm(DD[:, t, :, :H3], Wcrz, out=dR)
        dJ = dJ.transpose(0, 1).reshape(M, N, J2); del SS
    gy = torch.bmm(tr(dJ), Y); gb = dJ.sum(1); gx = torch.bmm(tr(dJ[..., :P]), Xa); g['pre.weight'] = torch.cat([gy[:, :P], gx[:, :, :NX]], 2); g['after.weight'] = gx[:, :, NX:]; g['pre.weight'][:, :, H:H + XL] -= 0. if con is None else con.view(M, 1, 1) * gx[:, :, NX:]; g['gate.weight'], g['post.weight'] = gy[:, P:P + 2], gy[:, P + 2:J_]; g['ask.weight'] = gy[:, J_:] * asks if turns else torch.zeros_like(p['ask.weight']); g['pre.bias'], g['gate.bias'], g['post.bias'] = gb[:, :P], gb[:, P:P + 2], gb[:, P + 2:J_]; g['look.weight'], g['wide.weight'] = ask_back(Xf, lk, KY, dKY, wd) if bool(wd.any()) else (torch.bmm(tr(dKY.view(M, N * K, P)), lk), torch.zeros_like(p['wide.weight']))
    if bool(sm.any()): g['look.weight'] = g['look.weight'] + torch.bmm(tr(dJ[..., :P]), FL_); g['wide.weight'] = g['wide.weight'] + torch.bmm(tr(dJ[..., :P]), CX) * wd
    g['wide.weight'] = g['wide.weight'] + G2
    for t in reversed(range(0 if turns else T)):
        LEARN.cell_bwd(M * b * H, M, b, T, t, HS, SV, dY, cr, gs, DD, EC, opts, block=H)
        if t: torch.baddbmm(gs, DD[:, t, :, H:], Wb, out=cr)
    DD = DD.view(M, N, 4 * H + 3); gi = torch.bmm(tr(DD[..., :H3]), Xf); gh = torch.bmm(tr(DD[..., H:]), HS[:, :T].reshape(M, N, H)); s = DD.sum(1); g['beat.weight'], g['beat.bias'], gh = torch.cat([torch.bmm(tr(DD[..., 4 * H:]), Xf), gh[:, H3:]], 2), s[:, 4 * H:], gh[:, :H3]
    if turns: gr = torch.bmm(tr(DD[..., :H3]), RQ.view(M, N, K * Q + Q)) * tell; g['back.weight'] = torch.cat([gr[:, H:], gr[:, :H]], 1)
    else: g['back.weight'] = torch.zeros_like(p['back.weight'])
    g['cell.weight_ih_l0'] = torch.cat([gi[:, H:], gi[:, :H]], 1); g['cell.weight_hh_l0'] = gh; g['cell.bias_ih_l0'] = torch.cat([s[:, H:H3], s[:, :H]], 1); g['cell.bias_hh_l0'] = s[:, H:4 * H]
    return torch.cat([g[k].reshape(M, -1) for k, _ in SPEC], 1)
class Adam:      # flock.Adam on one row a birth
    def __init__(s, th): s.m, s.v, s.t = torch.zeros_like(th), torch.zeros_like(th), torch.zeros(len(th), 1, device=DEV); s.bad = torch.zeros(len(th), device=DEV)      # bad: pushes thrown away because they were not numbers (12-26: a run of long lives broke on one)
    def step(s, th, g, lr, b1=.9, b2=.999):
        ok = g.square().sum(1, keepdim=True).isfinite(); s.bad += (~ok[:, 0]).float(); g = torch.where(ok, g, torch.zeros_like(g)); keep = (s.m.clone(), s.v.clone()) if not bool(ok.all()) else None; s.t += ok.float(); g = g * (1. / (g.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); s.m.lerp_(g, 1 - b1); s.v.mul_(b2).addcmul_(g, g, value=1 - b2)
        if keep: s.m.copy_(torch.where(ok, s.m, keep[0])); s.v.copy_(torch.where(ok, s.v, keep[1]))
        th -= ok * lr * (s.m / (1 - b1 ** s.t.clamp(min=1))) / ((s.v / (1 - b2 ** s.t.clamp(min=1))).sqrt() + 1e-8)
def gae(R, V, mk, gam, lam, DT): assert all(x.is_contiguous() for x in (R, V, mk, DT)), 'laid in memory in another order than the card reads (12-30, found by memory)'; M, T, n = R.shape; adv = torch.empty_like(R); LEARN.gae(M * n, M, n, T, R, V, mk, gam if torch.is_tensor(gam) else torch.full((M,), float(gam), device=DEV), lam, adv, DT, block=128); return adv
@torch.no_grad()
def learn_many(th, opt, Zs, g, opts=None, gams=None, lam=.95, epochs=4, parts=4, clip=.2, lr=5e-4, cuts=None):
    """several kinds of life in every push (12-26): each push holds a quarter of the lives of every kind, added up as one mean over all looks lived; surprises are weighed within their own kind.  With one kind it is learn().
    Zs: records; gams: for each record a number, or the kinds lived side by side in it [(lives, how far ahead), ..]: kinds of equal length are lived and pushed in one stroke, for the cost is counted in beats"""
    M = Zs[0][1].shape[0]; opts = torch.zeros(M, dtype=torch.int32, device=DEV) if opts is None else opts; K_, C_ = [], []
    for (X, a, LP, V, R, mk, _, hand, DT, FE, *FT), gam in zip(Zs, gams):
        T, n = a.shape[1:]; ks = gam if isinstance(gam, list) else [(n, gam)]; assert sum(c for c, _ in ks) == n; last = torch.zeros(M, T, n, XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & AFTER) > 0).view(M, 1, 1, 1); EL, EW = gone(DT, opts); s2 = lambda x: x.sum((1, 2), keepdim=True); AD, RT, s = [], [], 0
        for c, gm in ks: Rk, Vk, mkk, DTk = (x[:, :, s:s + c].contiguous() for x in (R, V, mk, DT)); s += c; adv = gae(Rk, Vk, mkk, gm, lam, DTk); m = (mkk & 1).float(); RT.append(adv + Vk); mu = s2(adv * m) / s2(m); AD.append((adv - mu) / ((s2((adv - mu) ** 2 * m) / s2(m)).sqrt() + 1e-6))
        K_.append((X, a, LP, torch.cat(AD, 2), torch.cat(RT, 2), FE, mk, hand, last, EL, EW, *FT)); C_.append([c for c, _ in ks])
    for _ in range(epochs):
        qs = []
        for cs in C_:
            s, ch = 0, []
            for c in cs: ch.append([x + s for x in torch.randperm(c, generator=g, device=DEV).chunk(parts)]); s += c
            qs.append([torch.cat(x) for x in zip(*ch)])
        for j in range(parts):
            c = sum((k[6].index_select(2, q[j]) & 1).sum((1, 2)).float() for k, q in zip(K_, qs)); d = 0
            for k, q, cu in zip(K_, qs, cuts or [1] * len(K_)):
                for h in q[j].chunk(cu): k_ = [x.index_select(2, h) for x in k]; d = d + push(th, *k_[:11], opts, clip=clip, cnt=c, FT=k_[11] if len(k_) > 11 else None)
            opt.step(th, d, lr)
@torch.no_grad()
def learn(th, opt, Z, g, opts=None, own=None, gam=.95, lam=.95, epochs=4, parts=4, clip=.2, lr=5e-4, con=None, near=None, cuts=1):      # cuts: the push of a part is added up from so many pieces, one after another (less room on the card, same push)
    #      # near: births whose choosing is pushed by a shorter look ahead (lambda, one a birth); the worth keeps lam
    X, a, LP, V, R, mk, _, hand, DT, FE, *FT = Z; ft = lambda q: FT[0].index_select(2, q) if FT else None; M, T, n = a.shape; last = torch.zeros(M, T, n, XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]
    opts = torch.zeros(M, dtype=torch.int32, device=DEV) if opts is None else opts; last *= ((opts & AFTER) > 0).view(M, 1, 1, 1)
    EL, EW = gone(DT, opts); adv = gae(R, V, mk, gam, lam, DT); m = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); ret = adv + V
    if near is not None:
        for l in sorted(set(near.tolist()) - {lam}): adv = torch.where((near == l).view(M, 1, 1), gae(R, V, mk, gam, l, DT), adv)
    mu = s2(adv * m) / s2(m); adv = (adv - mu) / ((s2((adv - mu) ** 2 * m) / s2(m)).sqrt() + 1e-6)
    if own is not None:      # own: births whose surprises are weighed against the surprises of that same life (as the gain of dopamine cells follows the spread of what a setting offers); no room name is used
        one = adv / ((adv * adv * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1) + .01).sqrt(); one = one / ((s2(one * one * m) / s2(m)).sqrt() + 1e-6); adv = torch.where(own.view(M, 1, 1), one, adv)
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            if cuts == 1: opt.step(th, push(th, *[x.index_select(2, q) for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con, FT=ft(q)), lr); continue
            c = (mk.index_select(2, q) & 1).sum((1, 2)).float(); opt.step(th, sum(push(th, *[x.index_select(2, h) for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con, cnt=c, FT=ft(h)) for h in q.chunk(cuts)), lr)
