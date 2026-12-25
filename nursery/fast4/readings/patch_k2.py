# line 5 of the stricter gate 3: room K asked only about the two pairs unseen longest (written into the record at 05:08, .50 for whoever remembers only one, two or three pairs; line .65)
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b in L: assert s.count(a) == 1, (f, s.count(a), a[:120]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n')
patch('strict.py', [
 ("hit = tot = fa = ftot = 0; by = torch.zeros(5, 2, device=DEV)", "hit = tot = fa = ftot = hit2 = tot2 = 0; by = torch.zeros(5, 2, device=DEV)"),
 ("hit += int(got.sum()); tot += int(old.sum());", "hit += int(got.sum()); tot += int(old.sum()); m2 = m[3] | m[4]; o2 = m2.any(1) & enough[t]; tot2 += int(o2.sum()); hit2 += int((m2.gather(1, a[t].clamp(max=2)[:, None])[:, 0] & (a[t] < 3) & o2).sum());"),
 ("room_K.worst = float(", "room_K.two = .5 * (hit2 / max(1, tot2) + 1 - fa / max(1, ftot)); room_K.worst = float("),
 ("R4 beats where the lamp has just switched", "K2 asked only about the two pairs unseen longest (shown 7 and 9 beats ago) and brand-new ones, half and half                 must exceed .65 (remembering one, two or three pairs: .50)\nR4 beats where the lamp has just switched"),
])
patch('lines.py', [
 ("r['Kstrict'], r['Kworst'] = q[0], room_K.worst", "r['Kstrict'], r['Kworst'], r['K2'] = q[0], room_K.worst, room_K.two"),
 ("'Ks': r['Kstrict'] > .5,", "'Ks': r['Kstrict'] > .5, 'K2': r['K2'] > .65,"),
 ("w {r['Kworst']:+.2f} | R4", "w {r['Kworst']:+.2f} K2 {r['K2']:.2f} | R4"),
 ("w {m(lambda r: r['Kworst']):+.2f} | R4", "w {m(lambda r: r['Kworst']):+.2f} K2 {m(lambda r: r['K2']):.2f} | R4"),
])
