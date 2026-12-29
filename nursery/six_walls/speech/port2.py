"""The brain step with na's board of pairs (na_check/pair_live/plain_5.py, PAIRS=1 SHEETS=16 FOOD=1, one second a look), written once more in numpy (12-30 06:10, speech).  No torch, no card.
   use:  port = port2(load_port()); port['give'](links); st = port['fresh2'](n); lg, st = port['beat2'](look, store, snd, felt, st)      names=1 with patches 'C CA': the look x sound sheet that says of every thing in view how well its own sound goes with what is heard now (soft: how much of a hearing is written; na's own is 1); awake=1: a voice that has nothing to say of this look is neither heard nor blamed      state = (h, SS, last, Sb, five, dv) with five = old reckoning 16 | food reckoning 27 | foretellings 27x4 | the sound before 8 | what lies on the patches 12x364
   python port2.py check      against torch (needs refpair.npz, made by 'python port2.py ref' behind the door)"""
import os, sys, math; S_ = 'WORK/'
import numpy as np; f32 = np.float32; NUM = dict(L=9, P=4, A=2, S=8, E=8, N=8, C=1)
def load_port():
    src = open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; a = 'lamp = np.zeros((n, 1), np.float32); x = np'; assert src.count(a) == 1; port = {}; exec(src.replace(a, 'lamp = np.full((n, 1), LAMP, np.float32); x = np'), port); port['LAMP'] = 0.; return port
def port2(port, patches='L P LL LP LA LS PA PS LE PE', names=0, keepn=.999, soft=.2, awake=0):
    PAT = patches.split(); VP = len(PAT); PC = [math.prod(NUM[c] for c in x) for x in PAT]; CUT = [sum(PC[:i]) for i in range(VP + 1)]; GB, Q, CB, PB, LAMB, FIRM, K, D, A, H, PP = (port[k] for k in 'GB Q CB PB LAMB FIRM K D A H PP'.split()); GV, G1 = GB + VP, GB + VP + 1; IX = np.repeat(np.arange(VP), PC); sg, EYE, joined, lin = port['sg'], port['EYE'], port['joined'], port['lin']; un = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); port.update(CUT=CUT, PAT=PAT, VP=VP)
    two = lambda x: (un(x)[..., :, None] * un(x)[..., None, :]).reshape(*x.shape[:-1], 64)
    def smax(x): x = np.exp(x - x.max(1, keepdims=True)); return x / x.sum(1, keepdims=True)
    def give(d):      # links of a brain; what it lacks is what na's organ is born with
        P = port['P']; P.update({k: np.asarray(d[k], f32) for k in P if k in d}); t = P['bank.trust']; P['pair.pace'] = np.asarray(d['pair.pace'], f32) if 'pair.pace' in d else np.repeat(np.array([[.5], [3.]], f32), VP, 1); P['pair.trust'] = np.asarray(d['pair.trust'], f32) if 'pair.trust' in d else np.full(VP, t[1:].mean(), f32)
        if P['pair.pace'].shape[1] != VP: P['pair.pace'] = np.repeat(np.array([[.5], [3.]], f32), VP, 1); P['pair.trust'] = np.full(VP, t[1:].mean(), f32)
        if 'bank.old' in d: P['bank.old'] = np.asarray(d['bank.old'], f32)
        else: P['bank.old'] = np.array([t[0], 0.], f32); t = t.copy(); t[0] = math.log(.3); P['bank.trust'] = t
        port['OPEN'] = np.repeat(sg(P['bank.ear']), CB, axis=1)
    def cells(thing, place, rest, lamp, tone, before, now, called=None):
        f = dict(L=np.concatenate([un(thing), rest], -1), P=np.concatenate([place, rest], -1), A=np.concatenate([lamp, 1 - lamp], -1), S=un(tone), E=un(before), N=un(now), C=called); out = []
        for x in PAT:
            u = f[x[0]]
            for c in x[1:]: u = (u[..., :, None] * f[c][..., None, :]).reshape(*u.shape[:-1], -1)
            out.append(u)
        return np.concatenate(out, -1)
    def each1(S, u): w = S * u[:, None]; return np.stack([w[:, :, CUT[v]:CUT[v + 1]].sum(2) for v in range(VP)], 1)      # n V Q
    def each4(S, u): return np.stack([np.einsum('nqc,nkc->nkq', S[:, :, CUT[v]:CUT[v + 1]], u[:, :, CUT[v]:CUT[v + 1]], optimize=True) for v in range(VP)], 1)      # n V k Q
    q0 = lambda x: (x * x).sum(-1, keepdims=True) / ((x * x).sum(-1, keepdims=True) + .01)
    def lit(tone, before, now, called):      # na, 12-30 06:22 (pair_three, AWAKE=1): how much every voice has to say at this look; a patch only if all it listens to is there
        one = np.ones_like(tone[:, :1]); l = dict(L=one, P=one, A=one, S=q0(tone), E=q0(before), N=q0(now), C=one if called is None else called ** 2); return np.concatenate([np.repeat(one, GB, 1), *(math.prod((l[c] for c in y), start=one) for y in PAT)], 1)
    def fresh2(n): h, SS, last, Sb, Lr, dv = port['fresh'](n); return h, SS, last, Sb, dict(Lr=np.zeros((n, GB), f32), Fe=np.zeros((n, G1), f32), Pd=np.zeros((n, G1, A), f32), ech=np.zeros((n, 8), f32), Sp=np.zeros((n, Q, CUT[-1]), f32), Sn=np.zeros((n, 8, 64), f32)), dv
    def beat2(look, store, snd, felt, st):
        P = port['P']; n = len(look); h0, SS, last, Sb, five, dv = st; S, S2 = SS[:, :Q], SS[:, Q:]; lamp = np.full((n, 1), port['LAMP'], f32) if np.ndim(port['LAMP']) == 0 else np.asarray(port['LAMP'], f32); x = np.concatenate([look.reshape(n, 24), snd, store[:, None], lamp, felt], 1); key = look @ P['look.weight'].T
        a = x @ P['cell.weight_ih_l0'].T + P['cell.bias_ih_l0']; b = h0 @ P['cell.weight_hh_l0'].T + P['cell.bias_hh_l0']; r, z = sg(a[:, :H] + b[:, :H]), sg(a[:, H:2 * H] + b[:, H:2 * H]); c = np.tanh(a[:, 2 * H:] + r * b[:, 2 * H:]); h = (1 - z) * c + z * h0
        pre = np.tanh(lin('pre', np.concatenate([h, x], 1))) / PP ** .5; lg = lin('gate', h); g, keep = sg(lg[:, 0]), sg(lg[:, 1]); post = np.tanh(lin('post', h)); f2 = (2 * g)[:, None, None]; kp = keep[:, None, None]
        S = S * kp + f2 * (post - (S @ pre[..., None])[..., 0])[..., None] * pre[:, None]; q = np.einsum('nqp,nkp->nkq', S, key)
        e_ = felt[:, D:D + K]; on = e_.sum(1, keepdims=True); l_ = last[:, :24].reshape(n, 3, 8); la, fe = last[:, 24:33], last[:, 33:50]; rested = felt[:, D + K:D + K + 1]; did = on + rested; V, E2, RK = P['wide.weight'], P['eye2.weight'], P['rest.key']
        env = np.concatenate([(l_ * (1 - e_)[..., None]).sum(1) * did, e_, la * did], 1); p2 = np.tanh(felt[:, :D] @ E2.T + rested * RK + env @ V.T) / PP ** .5; S2 = S2 * kp + f2 * (post - (S2 @ p2[..., None])[..., 0])[..., None] * p2[:, None]
        tot = look.sum(1); ls = np.concatenate([lamp, snd], 1); ask = [np.tanh(look[:, k] @ E2.T + np.concatenate([tot - look[:, k], np.broadcast_to(EYE[k], (n, 3)), ls], 1) @ V.T) for k in range(3)] + [np.tanh(RK + np.concatenate([tot, np.zeros((n, 3), f32), ls], 1) @ V.T)]; q2 = np.einsum('nqp,nkp->nkq', S2, np.stack(ask, 1))
        lw, lk = lg[:, 0:1] + P['bank.pace'][0], lg[:, 1:2] + P['bank.pace'][1]; was = l_.sum(1); pb = joined(felt[:, :D], was - (l_ * e_[..., None]).sum(1), e_, la[:, :1], la[:, 1:], fe) * on[..., None] + joined(None, was, None, la[:, :1], la[:, 1:], fe) * rested[..., None]
        raw = post[:, None] - np.einsum('ngqc,ngc->ngq', Sb, pb); Sb = Sb * sg(lk)[..., None, None] + (2 * sg(lw))[..., None, None] * raw[..., None] * pb[:, :, None]
        Lr = LAMB * five['Lr'] + did * (raw ** 2).mean(2); Fo = (five['Pd'] * felt[:, None, D + A:D + 2 * A]).sum(2); miss = (Fo - felt[:, 16:17]) ** 2
        ln = np.concatenate([np.broadcast_to(P['bank.trust'][1:], (n, GB)), np.broadcast_to(P['pair.trust'], (n, VP))], 1); s_ = math.exp(P['bank.trust'][0]); own = smax(-math.exp(P['bank.old'][0]) * Lr + ln[:, :GB]); lse = np.log(np.exp(ln).sum(1, keepdims=True)); belief = lambda F: smax(np.concatenate([ln - s_ * F[:, :GV], lse + P['bank.old'][1] - s_ * F[:, GV:]], 1))
        if awake: cw0 = np.maximum((un(np.einsum('nwc,nc->nw', five['Sn'], two(felt[:, :D]) * (1 - rested) * did)) * un(last[:, 25:33])).sum(1, keepdims=True), 0) if names else None; aw = np.concatenate([lit(last[:, 25:33], five['ech'], snd, cw0), np.ones((n, 1), f32)], 1); b0 = belief(five['Fe']) * aw; miss = miss * aw + (1 - aw) * ((b0 * Fo).sum(1, keepdims=True) / b0.sum(1, keepdims=True) - felt[:, 16:17]) ** 2      # who was silent is blamed as much as all who spoke were wrong together
        Fe = LAMB * five['Fe'] + did * miss; zz = belief(Fe); tr = np.concatenate([zz[:, :GB] + zz[:, GV:] * own, zz[:, GB:GV]], 1)
        AK = np.stack([joined(look[:, k], tot - look[:, k], np.broadcast_to(EYE[k], (n, 3)), lamp, snd, felt) for k in range(3)] + [joined(None, tot, None, lamp, snd, felt)], 1) * 3 ** .5; tone = la[:, 1:]; Sn = five['Sn']; cw, call = None, [None] * 4
        if names: k2 = two(felt[:, :D]) * (1 - rested) * did; had = np.einsum('nwc,nc->nw', Sn, k2); cw = np.maximum((un(had) * un(tone)).sum(1, keepdims=True), 0); Sn = Sn * keepn + soft * (un(snd) - had)[..., None] * k2[:, None] * ((snd * snd).sum(1) > 0)[:, None, None]; call = [np.maximum((un(np.einsum('nwc,nc->nw', Sn, two(look[:, k]))) * un(snd)).sum(1, keepdims=True), 0) for k in range(3)] + [np.zeros((n, 1), f32)]
        Sp = five['Sp']; tp = cells(felt[:, :D], e_, rested, la[:, :1], tone, five['ech'], snd, cw); sur = (post[:, None] - each1(Sp, tp))[:, IX].transpose(0, 2, 1); Sp = Sp * sg(lg[:, 1:2] + P['pair.pace'][1])[:, IX][:, None] + 2 * sg(lg[:, 0:1] + P['pair.pace'][0])[:, IX][:, None] * sur * tp[:, None]
        o0 = np.zeros((n, 1), f32); aq = np.stack([cells(look[:, k], np.broadcast_to(EYE[k], (n, 3)), o0, lamp, snd, tone, snd, call[k]) for k in range(3)] + [cells(np.zeros((n, 8), f32), np.zeros((n, 3), f32), o0 + 1, lamp, snd, tone, snd, call[3])], 1); qp = each4(Sp, aq) * 3 ** .5
        qg = np.einsum('ngqc,nkgc->ngkq', Sb, AK, optimize=True); wk = np.repeat(tr[:, None], 4, 1)
        if awake: wk = wk * np.stack([lit(snd, tone, snd, call[k]) for k in range(4)], 1); wk = wk / np.maximum(wk.sum(2, keepdims=True), 1e-6)      # who has nothing to say of this choice is not heard
        qb = np.einsum('nkg,ngkq->nkq', wk[:, :, :GB], qg) + np.einsum('nkg,ngkq->nkq', wk[:, :, GB:], qp); qg = np.concatenate([qg, qp, np.einsum('ng,ngkq->nkq', own, qg)[:, None]], 1)
        head = (lin('ctx', np.concatenate([h, snd], 1)) + P['see.bias'])[:, None]; part = q2 @ P['read2.weight'].T; base = np.concatenate([look @ P['see.weight'].T + P['where'] + head + q @ P['read.weight'].T, head + P['rest.where']], 1) + part; t = np.tanh(base + qb @ P['bank.read'].T) @ P['thing.1.weight'].T + P['thing.1.bias']; alone = np.tanh(base[:, None] + qg @ P['bank.read'].T) @ P['thing.1.weight'][1] + P['thing.1.bias'][1]
        L0 = np.exp(P['hand.prior'].reshape(A, A)); L0 = L0 / L0.sum(1, keepdims=True); dv = dv * sg(P['hand.pace'][1]); ac, en = felt[:, D + A:D + 2 * A, None], felt[:, None, D:D + A]; dv = dv + sg(P['hand.pace'][0]) * ac * (en - L0 - dv); M_ = L0 + dv; t = np.einsum('nae,neo->nao', M_, t); alone = np.einsum('nae,nge->nga', M_, alone)
        o = lin('act.2', np.tanh(lin('act.0', h))).reshape(n, A, 2); Pd = alone + o[:, None, :, 1]; o = o + t; w = o[..., 0]; w = w - w.mean(1, keepdims=True); w = w / np.sqrt(1 + (w * w).sum(1, keepdims=True) / FIRM ** 2)
        return w, (h, np.concatenate([S, S2], 1), np.concatenate([look.reshape(n, 24), lamp, snd, felt], 1), Sb, dict(Lr=Lr.astype(f32), Fe=Fe.astype(f32), Pd=Pd.astype(f32), ech=tone, Sp=Sp.astype(f32), Sn=Sn), dv)
    port.update(beat2=beat2, fresh2=fresh2, give=give); return port
def pick(st, ix): return tuple({k: v[ix] for k, v in x.items()} if isinstance(x, dict) else x[ix] for x in st)
if __name__ == '__main__' and sys.argv[1] == 'ref':      # torch once: fourteen looks of four lives, random, two brains
    os.environ.update(PAIRS='1', SHEETS='16', FOOD='1', CUDA_VISIBLE_DEVICES='-1'); G = S_ + 'na_check/pair_live/'; sys.path[:0] = [S_ + 'nursery/', G]; os.chdir(S_ + 'nursery'); sys.argv = ['x', '-']
    import torch, importlib.util as U; q = U.spec_from_file_location('plain_5', S_ + 'nursery/fast/plain_5.py', loader=None) if 0 else None; src = open(G + 'plain_5.py', encoding='utf-8').read(); J = type(sys)('plain_5'); J.__file__ = S_ + 'nursery/fast/plain_5.py'; sys.modules['plain_5'] = J; exec(compile(src, G + 'plain_5.py', 'exec'), J.__dict__); OP = 1901858568 - (1 << 31); files = [S_ + 'nursery/out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']; one1 = torch.load(S_ + 'nursery/night/live/one1/d32.pt', map_location='cpu', weights_only=True)[0]; torch.save(one1, S_ + 'mouth/_one1_0.pt'); p = J.load(files + [S_ + 'mouth/_one1_0.pt']); rs = np.random.RandomState(3); n = 4; T = 14; st = J.fresh(2, n, opts=OP); inp = dict(look=rs.randn(T, n, 3, 8).astype(f32), store=rs.rand(T, n).astype(f32), lamp=(rs.rand(T, n) < .4).astype(f32), snd=(rs.randn(T, n, 8) * (rs.rand(T, n, 1) < .7)).astype(f32), felt=np.zeros((T, n, 17), f32)); inp['look'] /= np.linalg.norm(inp['look'], axis=3, keepdims=True)
    for t in range(1, T): e = rs.randint(0, 4, n); al = rs.randint(0, 4, n); inp['felt'][t] = np.concatenate([np.where((e < 3)[:, None], inp['look'][t - 1][np.arange(n), np.minimum(e, 2)], 0), np.eye(4)[e], np.eye(4)[al], rs.randn(n, 1) * (e < 3)[:, None]], 1)
    out = []
    with torch.no_grad():
        for t in range(T): two_ = lambda k: torch.tensor(inp[k][t])[None].expand(2, *inp[k][t].shape); w, _, _, st = J.beat(p, two_('look'), two_('store'), two_('lamp'), two_('snd'), two_('felt'), st, OP, torch.ones(2, n)); out.append(w.numpy())
    np.savez(S_ + 'mouth/refpair.npz', w=np.stack(out), h=st[0].numpy(), five=st[5].numpy(), **inp); print('written', np.stack(out).shape, st[5].shape)
if __name__ == '__main__' and sys.argv[1] == 'check':
    sys.path.insert(0, S_ + 'mouth'); import ptnp; Z = np.load(S_ + 'mouth/refpair.npz'); port = port2(load_port()); a, b = 16 + 27 + 108, 16 + 27 + 108 + 26 + 8
    for m, d in enumerate((ptnp.load(S_ + 'nursery/out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'), ptnp.load(S_ + 'nursery/night/live/one1/d32.pt')[0])):
        port['give'](d); st = port['fresh2'](4); w = []
        for t in range(len(Z['look'])): port['LAMP'] = Z['lamp'][t][:, None]; x, st = port['beat2'](Z['look'][t], Z['store'][t], Z['snd'][t], Z['felt'][t], st); w.append(x)
        print(('home child', 'four days')[m], 'largest difference of the hand', float(np.abs(np.stack(w) - Z['w'][:, m]).max()), 'of the core', float(np.abs(st[0] - Z['h'][m]).max()), 'of the reckonings', float(np.abs(np.concatenate([st[4]['Lr'], st[4]['Fe'], st[4]['Pd'].reshape(4, -1)], 1) - Z['five'][m][:, :a]).max()), 'of the patches', float(np.abs(st[4]['Sp'].reshape(4, -1) - Z['five'][m][:, b:b + 12 * 364]).max()), flush=True)
