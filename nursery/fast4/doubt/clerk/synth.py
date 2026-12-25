"""The clerk's bench for fast4/verdict.py: writes made-up directories in the very format of tmp/hard4.sh (tag 'syn', never a judged infant) and runs an unchanged copy of verdict.py on them.
   python synth.py"""
import time, json, os, re, shutil, subprocess, sys, copy, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; NUR = HERE.parents[2]; SRC = NUR / 'fast4/verdict.py'; V = HERE / 'verdict_copy.py'
shutil.copyfile(SRC, V); assert hashlib.sha256(SRC.read_bytes()).digest() == hashlib.sha256(V.read_bytes()).digest()
R8 = 'ADGHKNPR'; DG = int(os.environ.get('CLERK_DIGITS', 3)); DW = int(os.environ.get('CLERK_DIGITS', 2))      # digits the made-up files carry (as they stand: 3, wiped twins 2)
GOOD = dict(held={k: (.95 if k != 'P' else .80, .20) for k in R8}, Nmark=.90, Nasked=7.6, alone={k: (.95, .10) for k in R8}, Nall=(.90, .01), paces={k: [.900, .895, .890, .885] for k in R8}, clock=([.0, .045, .068, .051], [.8, .8, .9, .85]), Kstrict=.70, K2=.80, R4=.80, LED6=.80, LED8=.70, D3=.90, F=.95, H2=.80, N1=.95, Nasks=7.6, Pnear=.60)
def being(**k): b = copy.deepcopy(GOOD); b.update(k); return b
def write(d, births, tag='syn', u=7800, sheet=5521, lives=8000, gifts=None, order=None, u_lines=None):
    """births: {number: being}; gifts: {number: gifts}"""
    d = Path(d); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); gifts = gifts or {b: 18614529 for b in births}; order = order or list(births); nm = lambda b, uu=u: f'{tag}_ADGHKNPR_{b}_u{uu}'
    rows = [f"# {time.strftime('%a %b %d %H:%M:%S     %Y')} {tag} u{u} sheet {sheet} lives {lives} births {' '.join(f'{b}:{gifts[b]}' for b in order)}"]
    for g in dict.fromkeys(gifts[b] for b in order):
        rows.append(f'## gifts {g}'); mine = [b for b in order if gifts[b] == g]
        for ks in ('ADHKNPR', 'G'):
            for b in mine: h = births[b]['held']; rows.append(f'{nm(b)} | ' + ' | '.join(f'{k} {h[k][0]:.{DG}f}/{h[k][1]:.{DW}f} {h[k][0] - h[k][1]:+.3f}' for k in ks) + (' | misled 0.700' if ks == 'G' else ' '))
    (d / 'rooms.txt').write_text('\n'.join(rows + ['# rooms done', '# all done']) + '\n', encoding='utf-8')
    ul = u if u_lines is None else u_lines
    (d / 'lines.json').write_text(json.dumps([dict(file=nm(b, ul), gifts=gifts[b], Nmark=x['Nmark'], Nasked=x['Nasked'], Kstrict=x['Kstrict'], Kworst=.3, K2=x['K2'], R4=x['R4'], LED6=x['LED6'], LED8=x['LED8'], D1=[.95, x['D3'], x['F']], D2=[.98, .97, .9], H2=x['H2'], H1=.7, N1=x['N1'], Nasks=x['Nasks'], Pnear=x['Pnear']) for b, x in ((b, births[b]) for b in order)]))
    q = lambda r, w: dict(right=round(r, 5), se=.005, alive=.9, lives=lives, asked=8., wiped=round(w, 5), wiped_se=.004)
    (d / 'alone.txt').write_text('\n'.join(f"{nm(b, ul)} | text\nJSON " + json.dumps(dict(file=nm(b, ul), n=lives, seed=sheet, opts=gifts[b], rooms={**{k: q(*births[b]['alone'][k]) for k in R8}, 'Nall': q(*births[b]['Nall'])})) for b in order) + '\n')
    (d / 'paces.txt').write_text('room by room: 1 a second / 2 / 4 / uneven;  X: more than .05 below the first\n' + '\n'.join(f"{nm(b, ul)} {gifts[b]} " + ' '.join(f'| {k} ' + '/'.join('%.*f' % (DG, x) + ('X' if x < births[b]['paces'][k][0] - .05 else '') for x in births[b]['paces'][k]) for k in R8) + ' | rooms that hold 8' for b in order) + '\n')
    (d / 'clock.txt').write_text('middle error of the first touch after a meal (1 a second / 2 / 4 / uneven) | wiped | first touch 10 50 90 % at each pace | meals a life\n' + '\n'.join(f"{nm(b, ul)} {gifts[b]} " + '/'.join('%.*f' % (DG, x) for x in births[b]['clock'][0]) + ' | ' + '/'.join('%.*f' % (DG, x) for x in births[b]['clock'][1]) + ' | 1.00-1.00-1.20 | 3.8 4.1 4.1 3.6 | holds' for b in order) + '\n')
    return d
def judge(*dirs):
    p = subprocess.run([sys.executable, os.environ.get('CLERK_VERDICT', str(V)), *map(str, dirs)], capture_output=True, text=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1', 'CLERK_TEST_TAG': 'syn'}); return p.returncode, p.stdout, p.stderr
def says(out): return {m[1]: (m[2], m[3]) for m in re.finditer(r'^(\d+): (both tiers|first tier|not) \| missed: (.*)$', out, re.M)}
def arm(out): return re.findall(r'\*\*first three of this arm(?: \([\d ]+\))?: ([^*]+)\*\*', out)
