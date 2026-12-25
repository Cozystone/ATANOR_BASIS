"""the table of one slow5 json: right share (standard error) for every infant, room and pace; the change from the infant's own score at one look a second with the standard error of that change
(the same life is lived at every pace, so lives are paired); the rule "no more than .05 below"; and room N's timing ruler under every reading.
   python table.py slow5_1500_1225.json [short]"""
import sys, os, json
import slow5 as S
HERE = os.path.dirname(os.path.abspath(__file__)); f = sys.argv[1]; J = json.load(open(os.path.join(HERE, f))); C = J['cells']; P = ('1', '0.5', '0.25', 'u'); SHOW = {'1': '1/s', '0.5': '2/s', '0.25': '4/s', 'u': 'uneven'}
short = lambda q: q.replace('g3b_ADGHKNPR_', '').replace('_u2000', '')
def lives(q, key): return S.perlife(f, q, key)[:2]
def change(q, room, p):
    (h1, a1), (h2, a2) = lives(q, f'{room} 1'), lives(q, f'{room} {p}'); s1, s2 = h1.sum() / a1.sum(), h2.sum() / a2.sum(); x = (h2 - s2 * a2) / a2.sum() - (h1 - s1 * a1) / a1.sum(); return float(s2 - s1), float((len(x) / (len(x) - 1) * (x ** 2).sum()).sqrt())
if 'short' in sys.argv[2:]:      # the bare table: right share (standard error) at 1/s, 2/s, 4/s, uneven; N's timing error, with memory and wiped; and mine beside the official sit at 1/s
    print(f'right share (standard error), dice {J["seed"]}, lives a cell {J["n"]} (G {4 * J["n"]})'); print(f'{"infant":10s} room ' + ' '.join(f'{SHOW[p]:<14s}' for p in P))
    for q in C:
        for room in 'ADGHKNPR': print(f'{short(q):10s} {room:4s} ' + ' '.join(f'{C[q][f"{room} {p}"]["right"]:.3f} ({C[q][f"{room} {p}"]["se"]:.4f})' for p in P))
    print('N, middle timing error (standard error), with memory | memory wiped; meals counted')
    for q in C: print(f'{short(q):10s} ' + ' '.join(f'{C[q]["N " + p]["ruler"]["middle"]:.3f} ({C[q]["N " + p]["ruler"]["se"]:.3f})' for p in P) + ' | ' + ' '.join(f'{C[q]["N " + p + " wiped"]["ruler"]["middle"]:.3f} ({C[q]["N " + p + " wiped"]["ruler"]["se"]:.3f})' for p in P) + ' | ' + ' '.join(str(C[q]['N ' + p]['ruler']['meals']) for p in P))
    print('at one look a second, mine / official sit, infants in the order', ' '.join(short(q) for q in C))
    for key in [r + ' 1' for r in 'ADGHKNPR'] + ['N 1 wiped']: print(f'{key[0] + key[3:]:8s} ' + ' '.join(f'{C[q][key]["right"]:.4f}/{C[q][key]["sit"]:.4f}' for q in C) + f' | questions asked {" ".join(str(C[q][key]["asked"]) for q in C)}; decided differently {" ".join(str(abs(round((C[q][key]["sit"] - C[q][key]["right"]) * C[q][key]["asked"]))) for q in C)}')
    sys.exit()
print(f'right share (standard error), dice {J["seed"]}, lives a cell {J["n"]} (G {4 * J["n"]}); in square brackets the change from the infant\'s own 1/s score (standard error of the change), X = more than .05 below')
print(f'{"infant":10s} {"room":4s} ' + ' '.join(f'{SHOW[p]:>13s}' + (' ' * 17 if p != '1' else '') for p in P) + '  official 1/s'); fails = {}
for q in C:
    for room in 'ADGHKNPR':
        r = []
        for p in P:
            z = C[q][f'{room} {p}']; s = f'{z["right"]:.3f} ({z["se"]:.4f})'
            if p != '1': d, e = change(q, room, p); s += f' [{d:+.3f} ({e:.3f})]' + ('X' if d < -.05 else ' '); d < -.05 and room != 'N' and fails.setdefault((q, p), []).append(room)
            r.append(s)
        print(f'{short(q):10s} {room:4s} ' + ' '.join(r) + f'  {C[q][room + " 1"]["sit"]:.3f}')
print('\nrooms more than .05 below the infant\'s own 1/s score (N left out: it is judged by the ruler)')
for q in C: print(f'{short(q):10s} ' + ' | '.join(f'{SHOW[p]}: {" ".join(fails.get((q, p), [])) or "none"}' for p in P[1:]))
print('\nroom N, middle error of the first touch after a meal (standard error), meals eaten from 24 s on; bar .12')
print(f'{"infant":10s} ' + ' '.join(f'{SHOW[p]:>22s}' for p in P) + '   | memory wiped at every look: 1/s 2/s 4/s uneven')
for q in C: print(f'{short(q):10s} ' + ' '.join(f'{C[q]["N " + p]["ruler"]["middle"]:.3f} ({C[q]["N " + p]["ruler"]["se"]:.3f}) {C[q]["N " + p]["ruler"]["meals"]:5d} m' for p in P) + '   | ' + ' '.join(f'{C[q]["N " + p + " wiped"]["ruler"]["middle"]:.2f}' for p in P))
print('\nroom N, the same with memory under other readings: first touch of any thing / touch itself from 24 s on / first touch once the hand had left the food; share of meals after which the hand was still on the food at the next look')
for q in C: print(f'{short(q):10s} ' + ' | '.join(f'{SHOW[p]} {z["any"]:.3f} / {z["from24"]:.3f} / {z["again"]:.3f}; {z["held"]:.2f}' for p in P for z in [C[q]['N ' + p]['ruler']]))
print('\nroom N, the two questions apart: left alone in the last second before | taken in the first second of ripeness')
for q in C: print(f'{short(q):10s} ' + ' | '.join(f'{SHOW[p]} {C[q]["N " + p]["kept_off"]:.3f} {C[q]["N " + p]["taken"]:.3f}' for p in P))
worst = max((abs(z['cut_short'][0] - z['right'] * z['cut_short'][1]) / (z['asked'] - z['cut_short'][1]), q, k) for q in C for k, z in C[q].items() if k[0] == 'N' and 'wiped' not in k); print(f'\nleaving out N questions cut short by the end of the life moves a score by at most {worst[0]:.4f} ({short(worst[1])}, {worst[2]})')
worst = max((abs(z['never_shown'][0] - z['right'] * z['never_shown'][1]) / (z['asked'] - z['never_shown'][1]), q, k, z['never_shown'][1], z['asked']) for q in C for k, z in C[q].items() if k[0] == 'K'); print(f'leaving out K pairs whose good one was never looked at while shown moves a score by at most {worst[0]:.4f} ({short(worst[1])}, {worst[2]}, {worst[3]} of {worst[4]} questions)')
print(f'largest |mine - official sit| at 1/s over all infants and rooms: {max(abs(z["sit"] - z["right"]) for q in C for z in C[q].values() if "sit" in z):.1e}')
