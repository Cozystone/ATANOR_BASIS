"""how much an infant's own value moves between two exam ages 100 updates apart (sixteen older grown infants, u1900 and u2000, read long ago), beside the chance error of the reading.   reads files only"""
import re, json, math
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/'; H = {}; se = json.load(open(NUR + 'tmp/g3doubt/clerk/se_g3b.json'))
for f in ('judge_g3b_u1900', 'judge_g3b_u2000', 'judge_g3b_rest_u1900', 'judge_g3b_rest_u2000'):
    for x in open(NUR + f'trial/{f}.txt', encoding='utf-8', errors='replace'):
        m = re.match(r'g3b_\w+_(\d+)_u(\d+) \|', x)
        if m:
            for k, v in re.findall(r'\| ([A-Z]) ([\d.]+)/', x): H.setdefault('1 ' + k, {}).setdefault(m[1], {})[m[2]] = (float(v), None)
heads = [x.strip() for f in ('judge_g3b_u1900', 'judge_g3b_u2000') for x in open(NUR + f'trial/{f}.txt', encoding='utf-8', errors='replace') if x.startswith('#')]; print(heads)
for f in ('six', 'ten'):
    for x in open(NUR + f'tmp/g3alone/out/{f}.txt', encoding='utf-8', errors='replace'):
        if x.startswith('JSON {'):
            r = json.loads(x[5:]); m = re.search(r'_(\d+)_u(\d+)', r['file']); R = {**{k: r['rooms'][k] for k in 'ADGKPR'}, 'N': r['rooms'].get('Nall') or r.get('Nall')}
            for k, q in R.items(): H.setdefault('2 ' + k, {}).setdefault(m[1], {})[m[2]] = (q['right'], q['se'])
print('reading | infants | mean change u1900 -> u2000 | spread of the change | of it chance error | the infant own wobble at one age (spread of the change without the chance error, over root 2)')
for k, v in H.items():
    d = [w['2000'][0] - w['1900'][0] for w in v.values() if len(w) == 2]
    if len(d) < 3: continue
    m = sum(d) / len(d); s = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** .5
    if k[0] == '2': e = (sum(w['2000'][1] ** 2 + w['1900'][1] ** 2 for w in v.values() if len(w) == 2) / len(d)) ** .5
    else: e = (2 * sum((q[k[2]]['se'] * (q[k[2]]['lives'] / 8000) ** .5) ** 2 for q in se.values()) / len(se)) ** .5
    print(f'{k} | {len(d)} | {m:+.4f} | {s:.4f} | {e:.4f} | {max(0., s * s - e * e) ** .5 / 2 ** .5:.4f}')
