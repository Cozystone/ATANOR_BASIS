"""chance to pass a line by luck, from the chance errors measured here.   python luck.py
   one line at stake, everything else safe; both ages from different sheets; the trio of an arm; at least one of the four arms.  Readings of lines.py: all infants live the same lives, so their errors go together (shared.py)"""
import json, re, math, os, torch
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/'; HERE = NUR + 'tmp/g3doubt/clerk/'; jl = lambda f: json.load(open(HERE + f)); torch.manual_seed(1)
tp, gb, mt, mg = jl('se_tp.json'), jl('se_g3b.json'), jl('mine_tp.json'), jl('mine_g3b.json')
alone = {}
for grp, f in (('tp', 'trial/hard4_tp_u600_7/alone.txt'), ('g3b', 'tmp/g3alone/out/six.txt'), ('g3b', 'tmp/g3alone/out/ten.txt')):
    for x in open(NUR + f, encoding='utf-8', errors='replace'):
        if x.startswith('JSON {'): r = json.loads(x[5:]); alone[(grp, r['file'])] = {**{k: r['rooms'][k] for k in 'ADGKPR'}, 'N': r['rooms'].get('Nall') or r.get('Nall')}
AL = dict(A=8000, D=4000, G=28000, K=6000, N=4000, P=4000, R=4000); PUB = dict(G=16000)
V = {}      # line -> list of (group, value, chance error at the published number of lives)
for g, S in (('tp', tp), ('g3b', gb)):
    for f, r in S.items():
        for k in 'ADGKNPR': V.setdefault('1 ' + k, []).append((g, r[k]['right'], r[k]['se'] * (r[k]['lives'] / PUB.get(k, 8000)) ** .5))
for g, S in (('tp', mt), ('g3b', mg)):
    for f, r in S.items():
        V.setdefault('1 N, unasked counted', []).append((g, r['Nmark'][0], r['Nmark'][1] / 2)); V.setdefault('1 N, questions a life', []).append((g, r['Nasks'][0], r['Nasks'][1] / 2))
        for k in ('Ks', 'K2', 'R4', 'L6', 'L8', 'D3', 'F', 'H2', 'N1', 'Pn'): V.setdefault('4 ' + k, []).append((g, r[k][0], r[k][1] * (2000 / (16000 if k in ('H2', 'N1') else 8000)) ** .5))
for (g, f), r in alone.items():
    for k in 'ADGKNPR': q = r[k]; V.setdefault('2 ' + k, []).append((g, q['right'], q['se'] * (q.get('lives', AL[k]) / AL[k]) ** .5))
pc = {**jl('paces_a.json'), **jl('paces_b.json')}; txt = {}
for x in open(NUR + 'trial/hard4_tp_u600_7/paces.txt', encoding='utf-8'):
    m = re.match(r'(\S+_u\d+) \d+ ', x)
    if m:
        for k, v in re.findall(r'\| ([A-Z]) ([\d.X/]+)', x): v = [float(y.rstrip('X')) for y in v.split('/')]; j = min((1, 2, 3), key=lambda j: v[j]); txt.setdefault(k, []).append((v[j] - v[0], j))
for k in 'ADGHKPR':
    s = [sum(pc[f][k]['se_fall'][j] for f in pc) / len(pc) for j in range(3)]; V['3 ' + k] = [('tp', d, s[j - 1]) for d, j in txt[k]]
LINE = {**{'1 ' + k: v for k, v in dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841).items()}, '1 N, unasked counted': .825, '1 N, questions a life': 7., **{'2 ' + k: v for k, v in dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881).items()}, **{'3 ' + k: -.05 for k in 'ADGHKPR'}, **{'4 ' + k: v for k, v in dict(Ks=.50, K2=.65, R4=.65, L6=.60, L8=.55, D3=.65, F=.80, H2=.55, N1=.84, Pn=.48).items()}}
RHO = {'1 N, unasked counted': .38, '1 N, questions a life': .9, '4 Ks': .4, '4 K2': .4, '4 R4': .2, '4 L6': .73, '4 L8': .73, '4 D3': .12, '4 F': .09, '4 H2': .5, '4 N1': .03, '4 Pn': .4}
ph = lambda x: .5 * (1 + math.erf(x / 2 ** .5)); T = 2000000; common, own = torch.randn(T // 4, 1), torch.randn(T // 4, 12)
def chances(shift, rho):
    """shift: (true value - effective line) / chance error.  -> one age, both ages, trio at both ages, any of four arms"""
    p = ph(shift)
    if not rho: q = p ** 6; return p, p * p, q, 1 - (1 - q) ** 4
    ok = (rho ** .5 * common + (1 - rho) ** .5 * own + shift > 0).view(-1, 4, 3).all(2)      # arms of one age
    perm = ok[torch.randperm(len(ok))]; both = ok & perm; return p, p * p, float(both[:, 0].double().mean()), float(both.any(1).double().mean())
print('line | number | chance error at the published lives (near the line) | on the line: one age, both, trio, any arm | .01 below: one age, both, trio, any arm | practice infants least..most, within 2 errors | grown g3b least..most, within 2 errors')
for k, L in LINE.items():
    v = V[k]; near = sorted(v, key=lambda x: abs(x[1] - L))[:6]; s = sum(x[2] for x in near) / len(near); rnd = .0005 if k[0] == '1' and len(k) == 3 and k != '1 P' else 0.; rho = RHO.get(k, 0); a, b = chances(rnd / s, rho), chances((-(.1 if 'questions' in k else .01) + rnd) / s, rho); cell = lambda g: (lambda w: f"{min(x[1] for x in w):.3f}..{max(x[1] for x in w):.3f}  {sum(abs(x[1] - L) <= 2 * s for x in w)} of {len(w)}" if w else '-')([x for x in v if x[0] == g])
    print(f"{k:22s} | {L:.4g} | {s:.4f} | " + ' '.join(f'{x:.3f}' for x in a) + ' | ' + ' '.join(f'{x:.2g}' if x < .001 else f'{x:.3f}' for x in b) + f" | {cell('tp')} | {cell('g3b')}")
