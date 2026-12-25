"""fast9/engine.py: what the joined bank is asked, and the push on its ears, by joint.cu instead of by big tables (12-25 17:15).  The old way stays under OLDJOIN=1, for the comparison."""
from pathlib import Path
p = Path('fast9/engine.py'); t = p.read_text(encoding='utf-8')
def sub(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:80]); t = t.replace(a, b)
sub("def joined(p, Xf, lk, stil, FQ, on5):", """_joint, OLDJOIN = {}, bool(os.environ.get('OLDJOIN'))
def JOINT(tk):
    if tk not in _joint: _joint[tk] = rt.build((HERE / 'joint.cu').read_text(), (f'-DTK={tk}',))
    return _joint[tk]
def ears_of(p, stil, on5): M = len(p['bank.rest']); return [p['bank.' + k].contiguous() for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'ear')] + [torch.zeros(M, device=DEV) if stil is None else stil.view(M).contiguous(), on5.float().view(M).contiguous()]
def ears_push(p, S, stil, on5):
    \"\"\"from the sums of joint_bwd (M, 192, 51) to the push on every wire and dial\"\"\"
    M = len(S); s = p['bank.ear'].sigmoid(); o1 = s[:, 1].repeat_interleave(CB, 1)[..., None]; tp = p['bank.place'].tanh(); dial = lambda x: x.view(M, GB, CB).sum(2); dp = S[..., 17:20]
    return {'bank.look': S[..., :8], 'bank.near': S[..., 8:16] - S[..., :8], 'bank.rest': torch.zeros_like(p['bank.rest']) if stil is None else S[..., 16], 'bank.place': dp * o1 * (1 - tp ** 2), 'bank.lamp': S[..., 20:22], 'bank.sound': S[..., 22:30], 'bank.past': S[..., 30:47], 'bank.ear': torch.stack([dial(S[..., 47]), dial((dp * (tp - 1)).sum(2)), dial(S[..., 48]), dial(S[..., 49]), dial(S[..., 50]) * on5.float().view(M, 1)], 1) * s * (1 - s)}
def joined(p, Xf, lk, stil, FQ, on5):""")
sub("else FQ; UB, CJ = joined(p, Xf, lk, stil, FB, pa); KB = UB.contiguous(); SB_, met = stamps(UB, X, stil); JB = torch.cat([SB_, J[..., P:]], 2); dd = met.sum(3).view(M, N).contiguous(); qb,", """else FQ
            if OLDJOIN: UB, CJ = joined(p, Xf, lk, stil, FB, pa); KB = UB.contiguous(); SB_, met = stamps(UB, X, stil); JB = torch.cat([SB_, J[..., P:]], 2); dd = met.sum(3).view(M, N).contiguous()
            else: sf, ears = (NX if FB is FQ else 17), ears_of(p, stil, pa); KB, JB, dd = e(M, N, TK, PB), e(M, N, PB + 2 + Q), e(M, N); JOINT(TK).joint_fwd(M * b * PB, M, b, T, X, FB, sf, J, J_, *ears, KB, JB, dd, block=PB)
            qb,""")
sub("on_ = bk.float(); stamps_back(dJB[..., :PB], met, dKB); g.update({k_: x_ * on_.view(M, *[1] * (x_.dim() - 1)) for k_, x_ in joined_back(p, Xf, lk, stil, FB, UB, dKB, CJ).items()}); del UB, KB, dKB, CJ, JB;", """on_ = bk.float()
    if has2 and bk is not None:
        if OLDJOIN: stamps_back(dJB[..., :PB], met, dKB); gj = joined_back(p, Xf, lk, stil, FB, UB, dKB, CJ); del UB, CJ
        else: GJ = e(M, b, PB, 51); JOINT(TK).joint_bwd(M * b * PB, M, b, T, X, FB, sf, *ears, dKB, dJB, GJ, block=PB); gj = ears_push(p, GJ.sum(1), stil, pa); del GJ
        g.update({k_: x_ * on_.view(M, *[1] * (x_.dim() - 1)) for k_, x_ in gj.items()}); del KB, dKB, JB;""")
p.write_text(t, encoding='utf-8', newline='\n'); print('done')
