"""puts the second ruler (living on) beside the first in judge_s2.py (12-30 08:20, seat na)"""
import os
s = open('judge_s2.py', encoding='utf-8', newline='').read(); cr = '\r\n' in s; s = s.replace('\r\n', '\n')
def R(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
R("(515243, 515244, 1000, 2000) if DRESS else (610003, 610004, 1000, 2000);      #", "(515243, 515244, 1000, 2000) if DRESS else (610003, 610004, 1000, 2000); SHEET3, N3, DOORS = (515145, 40, 4) if TRY else (515245, 400, 8) if DRESS else (610005, 400, 8)      # SHEET3: beside ONE, the same links while living on (lived_on.py)      #")
R("def told(two, out, say=print):", '''def on_line(on, who, say=print):      # beside ONE, with a name of its own, never in its place (written 12-30 08:20, before the dress rehearsal): the same links, asked while she lives on ; against the higher of birth and of all the copies that have lived as long without this kind
    out, first, z_ = {}, {'X': who['XY'], 'Y': who['YX']}, 4 if DRESS else 8; need = 4 if DRESS else 7; say(f'BESIDE ONE, living on: {DOORS} rooms of the kind in a row, links frozen, the mind carried through every door, counted from the second room on (the second ruler: ONE stands or falls by itself)')
    for k in 'XY':
        other = [i for ix in who.values() for i in ix if i not in first[k]]; b, h = float(on['birth'][k][0][1, 0]), on['half'][k][0][1]; o = float(h[other].mean()); g = h[first[k]] - max(b, o); ok = bool(g.mean() >= .10 and (g >= .05).sum() >= need); e = on['end'][k][0][1]; out[f'on {k}'] = dict(birth=b, others=o, lived=float(h[first[k]].mean()), gain=float(g.mean()), over05=int((g >= .05).sum()), stands=ok)
        say(f'  {k}: at birth {b:.3f}, lived as long without it {o:.3f}, lived it {float(h[first[k]].mean()):.3f} | gain over the higher {s(g.mean())} (copies {f(g)}), {int((g >= .05).sum())} of {z_} by .05 | {"stands" if ok else "does not stand"} | on the fourth night: those that met it first {float(e[first[k]].mean()):.3f}, second {float(e[who["YX" if k == "X" else "XY"]].mean()):.3f}')
    out['LIVING ON'] = v = 'YES' if out['on X']['stands'] and out['on Y']['stands'] else 'NO' if max(out['on X']['gain'], out['on Y']['gain']) < .05 else 'NOT KNOWN'; say(f'  LIVING ON: {v}'); return out
def told(two, out, say=print):''')
R("    say('  둘이 나눠 가진 조각: '", '''    if 'LIVING ON' in out: one_, on_ = out['ONE'] == 'YES', out['LIVING ON'] == 'YES'; say('  두 자를 나란히: ' + ('빈 머리로 재도, 이어 살며 재도 배운 것이 나온다' if one_ and on_ else '빈 머리로는 배운 것이 나오는데, 이어 살 때는 앞 방의 것에 가려 줄만큼 안 나온다' if one_ else '첫째 줄(빈 머리)은 안 섰다. 이어 살며 재면 줄만큼 나온다: 배운 것이 살던 머리와 맞물려야 나온다는 뜻이고, "넘었다"고는 하지 않는다' if on_ else '어느 자로 재도 줄만큼은 아니다') + f' (빈 머리 {out["one X"]["gain"]:+.3f} {out["one Y"]["gain"]:+.3f}, 이어 살며 {out["on X"]["gain"]:+.3f} {out["on Y"]["gain"]:+.3f})')
    say('  둘이 나눠 가진 조각: \'''')
R("low = starved(); g1 = dict(X=who['XY'], Y=who['YX'])", "low = starved(); g1 = dict(X=who['XY'], Y=who['YX']); out.update(on_line(torch.load(f'{HERE}/{TAG}_on.pt'), who) if os.path.exists(f'{HERE}/{TAG}_on.pt') else {})")
R("    torch.save(last, f'{HERE}/{TAG}_last.pt'); print('kept; now: judge')", '''    import lived_on as LO; on = {}
    for nm, th in (('birth', B), ('half', H), ('end', D)): th = th.clone(); th[:, E.OFF['bank.trust'][0]] = math.log(.3); on[nm] = {k: tuple(x.cpu() for x in LO.lived_on(T2, E.named(th), name[k], N3, SHEET3, DOORS, together=max(1, min(24, 8000 // N3)))) for k in 'XY'}
    print('living on read, %.0f s' % (time.time() - t0), flush=True); torch.save(on, f'{HERE}/{TAG}_on.pt'); torch.save(last, f'{HERE}/{TAG}_last.pt'); print('kept; now: judge')''')
a = "for k in sorted({(x['ONE'], x['TWO']) for x in r})))"
R(a, a + '''
    w2 = made()[2] if DRESS else who; n_ = sum(map(len, w2.values()))
    def on_(up, others=0., sd=.012):      # the second ruler on made-up scores
        o = {'birth': {}, 'half': {}, 'end': {}}; row = lambda v: (torch.stack([v] * 4), None)
        for k in 'XY': h = .70 + others + sd * torch.randn(n_, generator=g); h[w2['XY' if k == 'X' else 'YX']] += up; o['birth'][k] = row(torch.tensor([.70])); o['half'][k] = o['end'][k] = row(h)
        return o
    for nm, want, kw in (('living on: nothing changes', 'NO', dict(up=0.)), ('living on: learns', 'YES', dict(up=.13)), ('living on: all got better, whatever they lived', 'NO', dict(up=0., others=.13)), ('living on: a little', 'NOT KNOWN', dict(up=.08))): r = [on_line(on_(**kw), w2, say=lambda *_: None)['LIVING ON'] for _ in range(40)]; print(f'{nm:46s} wanted {want} | {sum(x == want for x in r)} of 40')''')
compile(s, 'judge', 'exec'); open('judge_s2.new', 'w', encoding='utf-8', newline='').write(s.replace('\n', '\r\n') if cr else s); os.replace('judge_s2.new', 'judge_s2.py'); print('ok', cr)
