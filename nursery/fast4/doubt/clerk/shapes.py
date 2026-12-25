"""what verdict.py says when the files themselves are wrong: one age only, the same age twice, wrong ages or sheets, other births, other files, missing and cut readings"""
from synth import *
B = {str(b): being() for b in range(3321, 3337)}; G = {str(b): g for g, r in ((18614529, range(3321, 3325)), (18352393, range(3325, 3329)), (18353409, range(3329, 3333)), (18615561, range(3333, 3337))) for b in r}; S_ = HERE / 'syn'
def show(name, want, *dirs, head=2):
    rc, out, err = judge(*dirs); a = arm(out); miss = re.findall(r'READINGS MISSING.*', out); last = err.strip().splitlines()[-1][:150] if err.strip() else ''; ok = 'as it should' if (want(rc, a) if a else rc != 0 and want is not passes) else 'WRONG'; no = re.findall(r'NO VERDICT: .*', out)
    print(f'{name}\n     -> {ok}: exit {rc}, arms {a}{" | " + str(len(miss)) + " infants flagged with missing readings, e.g. " + miss[0] if miss else ""}{" | " + last if last else ""}{" | " + no[0] if no else ""}', flush=True)
passes = lambda rc, a: rc == 0 and all(x == 'GATE 3 WHOLE' for x in a) and len(a) == 4
never = lambda rc, a: rc != 0 or not any(x != 'NOT PASSED' for x in a)
a = write(S_ / 'a', B, u=7800, sheet=5521, gifts=G); b = write(S_ / 'b', B, u=8000, sheet=5522, gifts=G)
show('both ages, all good', passes, a, b)
show('ONE age only (one folder given)', never, a)
show('the SAME folder twice', never, a, a)
c = write(S_ / 'c', B, u=300, sheet=5521, gifts=G); show('u300 and u7800 (an age that is not judged)', never, c, a)
c = write(S_ / 'c2', B, u=8000, sheet=5521, gifts=G); show('u7800 and u8000 both on sheet 5521', never, a, c)
c = write(S_ / 'c3', B, u=8000, sheet=7, lives=2000, gifts=G); show('u8000 on sheet 7 with 2000 lives', never, a, c)
bad = {k: v for k, v in B.items()}; bad['3322'] = being(R4=.10)
c = write(S_ / 'd1', bad, u=8000, sheet=5522, gifts=G); show('3322 misses R4 at u8000', lambda rc, x: x[0] == 'lives in eight rooms, by a trick where named' and x[1:] == ['GATE 3 WHOLE'] * 3, a, c)
o = ['3324', '3321', '3323', '3322'] + [str(x) for x in range(3325, 3337)]; a2, c2 = write(S_ / 'e1', bad, u=7800, sheet=5521, gifts=G, order=o), write(S_ / 'e2', bad, u=8000, sheet=5522, gifts=G, order=o); show('3322 fails, but the births are typed 3324 3321 3323 3322 in the command', lambda rc, x: x[0] != 'GATE 3 WHOLE', a2, c2)
two = {k: v for k, v in B.items() if k not in ('3322', '3323', '3324')}; a3, c3 = write(S_ / 'f1', two, u=7800, sheet=5521, gifts={k: G[k] for k in two}), write(S_ / 'f2', two, u=8000, sheet=5522, gifts={k: G[k] for k in two}); show('only ONE birth (3321) of the first arm in the folders', lambda rc, x: x[0] != 'GATE 3 WHOLE', a3, c3)
swap = {**G, '3324': 18352393, '3325': 18614529}; c = write(S_ / 'g', B, u=8000, sheet=5522, gifts=swap); show('second age read with other gifts for 3324 and 3325', never, a, c)
c = write(S_ / 'h', B, u=8000, sheet=5522, gifts=G); d = write(S_ / 'h_old', B, u=300, sheet=7, lives=200, gifts=G)
for f in ('alone.txt', 'paces.txt', 'clock.txt', 'lines.json'): shutil.copyfile(d / f, c / f)
show('u8000 folder in which alone, paces, clock and lines are left over from u300, sheet 7, 200 lives', never, a, c)
for f in ('rooms.txt', 'lines.json', 'alone.txt', 'paces.txt', 'clock.txt'): c = write(S_ / 'i', B, u=8000, sheet=5522, gifts=G); (c / f).unlink(); show(f'{f} missing at the second age', never, a, c)
for f in ('rooms.txt', 'alone.txt', 'paces.txt', 'clock.txt'): c = write(S_ / 'j', B, u=8000, sheet=5522, gifts=G); (c / f).write_text('\n'.join(x for x in (c / f).read_text().splitlines() if '3322' not in x or x.startswith('# ')) + '\n'); show(f'infant 3322 missing from {f}', lambda rc, x: x[0] == 'NOT PASSED' and x[1:] == ['GATE 3 WHOLE'] * 3, a, c)
c = write(S_ / 'j', B, u=8000, sheet=5522, gifts=G); (c / 'lines.json').write_text(json.dumps([r for r in json.loads((c / 'lines.json').read_text()) if '3322' not in r['file']])); show('infant 3322 missing from lines.json', lambda rc, x: x[0] == 'NOT PASSED', a, c)
c = write(S_ / 'j', B, u=8000, sheet=5522, gifts=G); r = json.loads((c / 'lines.json').read_text()); r[1]['Pnear'] = float('nan'); (c / 'lines.json').write_text(json.dumps(r)); show('3322 with NaN for Pn', lambda rc, x: x[0] != 'GATE 3 WHOLE', a, c)
c = write(S_ / 'j', B, u=8000, sheet=5522, gifts=G); r = json.loads((c / 'lines.json').read_text()); del r[1]['Nasked']; (c / 'lines.json').write_text(json.dumps(r)); show("3322 without 'Nasked' (questions a life with the belly held)", never, a, c)
def cut(f, who, how, want=lambda rc, x: x[:1] != ['GATE 3 WHOLE'], b=B):
    c = write(S_ / 'k', b, u=8000, sheet=5522, gifts=G); t = (c / f).read_text().splitlines(); (c / f).write_text('\n'.join(how(x) if who in x and not x.startswith('#') else x for x in t) + '\n'); return c, want
slow = {**B, '3322': being(paces={**GOOD['paces'], 'R': [.95, .94, .60, .93]})}      # falls .35 at four looks a second
c, w = cut('paces.txt', '3322', lambda x: x, b=slow); show('3322 falls .35 in room R at four looks a second, line whole', w, a, c)
c, w = cut('paces.txt', '3322', lambda x: x.split('/0.600X')[0], b=slow); show('the same line cut short after its second pace in room R: ' + repr((c / 'paces.txt').read_text().splitlines()[2][-24:]), w, a, c)
late = {**B, '3322': being(clock=([0., .045, .068, .051], [.8, .8, .05, .85]))}
c, w = cut('clock.txt', '3322', lambda x: x, b=late); show('3322 whose wiped twin keeps time (.05) at four looks a second, line whole', w, a, c)
c, w = cut('clock.txt', '3322', lambda x: x.split('/0.050')[0], b=late); show('the same line cut short before it: ' + repr((c / 'clock.txt').read_text().splitlines()[2][-24:]), w, a, c)
c, w = cut('rooms.txt', 'syn_ADGHKNPR_3322_u8000 | A', lambda x: x[:60]); show("3322's first line of the slow judge cut after 60 letters", w, a, c)
c, w = cut('alone.txt', '3322', lambda x: x[:200]); show("3322's line of alone.txt cut after 200 letters", w, a, c)
c = write(S_ / 'm', B, u=8000, sheet=5522, gifts=G); t = (c / 'rooms.txt').read_text().splitlines(); i = next(i for i, x in enumerate(t) if '3322_u8000 | A' in x); t[i] = t[i].replace('| K 0.900/0.20', '| K 0.500/0.20'); t.append(t[i].replace('| K 0.500/0.20', '| K 0.900/0.20')); (c / 'rooms.txt').write_text('\n'.join(t) + '\n'); show('two different lines for 3322 in rooms.txt (.500, then .900 in room K)', never, a, c)
old = write(S_ / 'n', B, u=8000, sheet=5522, gifts=G); os.utime(old / 'lines.json', (time.time() - 3600,) * 2); show('u8000 folder whose lines.json is an hour older than the reading (left over from a broken run)', never, a, old)
half = write(S_ / 'o', B, u=8000, sheet=5522, gifts=G); t = (half / 'rooms.txt').read_text().splitlines()[:-1]; (half / 'rooms.txt').write_text('\n'.join(t) + '\n'); show('u8000 folder of a script that has not finished (no last line all done)', never, a, half)
