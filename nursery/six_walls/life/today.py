"""how the child itself lived, from the keeper's own notes (keeper_8786.jsonl) and nothing else: python today.py [HOURS]"""
import json, os, sys, time, statistics as S
H = float((sys.argv[1:2] or [24])[0]); p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'keeper_8786.jsonl'); now = time.time(); year = time.strftime('%Y-')
L = [json.loads(l) for l in open(p, encoding='utf-8')]; t = lambda x: time.mktime(time.strptime(year + x['at'], '%Y-%m-%d %H:%M:%S')); L = [x for x in L if now - t(x) < H * 3600]; m = [x for x in L if x['kind'] == 'move']; ok = sorted((x for x in m if 'lost' not in x), key=lambda x: x['after'])
if not ok: sys.exit('no moves in that time')
a = [x['after'] for x in ok]; low = min(ok, key=lambda x: x['belly']); far = ok[-1]; h = (t(m[-1]) - t(L[0])) / 3600
print(f"{time.strftime('%m-%d %H:%M')} the last {h:.1f} hours: food moved {len(m)} times ({len(m) / max(h, .02):.0f} an hour), found again every time but {len(m) - len(ok)} (moved by somebody else)")
print(f"looks until it ate again: half within {S.median(a):.0f}, nine in ten within {a[int(.9 * (len(a) - 1))]}, longest {far['after']} ({far['at']}, tried {' '.join(far['tried'])}); first other thing it tried was the food {sum(x['right'] for x in ok) / len(ok):.2f} (one who knows nothing .50)")
print(f"lowest belly when it reached food: {low['belly']} ({low['at']}, after {low['after']} looks)")
print('tried first, when the food ran out at red / blue / yellow:', ' | '.join(f"{f}: " + ', '.join(f"{k} {sum(x['frm'] == f and x['first_other'] == k for x in ok)}" for k in ('red', 'blue', 'yellow') if k != f) for f in ('red', 'blue', 'yellow')))
