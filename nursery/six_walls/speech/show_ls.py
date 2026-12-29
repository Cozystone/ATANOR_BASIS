import sys
for f in sys.argv[1:]:
    try: L = open(f, encoding='utf-8').read().split('\n')
    except OSError: continue
    r = {}; ls = {}
    for x in L[2:]:
        if ' ear' in x[:20] and '|' in x and 'heeds,' not in x and 'lures, ' not in x and 'listens, ' not in x: c = x.split('|'); q = c[1].split(); r[c[0].strip()] = f'{q[0]}>{q[-1]} told {c[6].strip()} first {c[-1].split()[-2] if len(c[-1].split()) > 1 else "-"}'
        elif 'lures, ' in x and '- ' not in x.split('part by part:')[1][:6]: k = x.split('lures, ')[1].split('|')[0].strip(); q = x.split('part by part:')[1].split('|')[0].split(); r[k] += f' [{q[0]} > {q[-1]}]'
        elif 'listens, ' in x: c = x.split('|'); k = c[0].split('listens,')[1].strip(); ls[k] = ' ; '.join(y.strip().rsplit(' ', 6)[0].split(',')[-1].strip()[:12] + ' ' + y.split()[-6] + '>' + y.split()[-1] for y in c[1:])
    print(f'{f[:-4]:20s}', ' | '.join(k.replace('recall ear', 'she') + ' ' + v + ('  lets in: ' + ls[k] if k in ls and 'openears' not in k else '') for k, v in r.items()))
