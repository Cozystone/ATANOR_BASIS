"""(lead, 12-30 11:39)  THE LEDGER OF PARTS.  The founder (11:22, 11:32): parts are not emergence ; do not stuff parts in to make a thing work and forget to take them out.   parts.json is the truth ; this program writes the page from it ; the door (room.py) reads it whenever anybody goes in and says which part is past its day.
  python -X utf8 parts_make.py            write the page
Fields: name, side (home = works in the home child ; copy = tried on copies only ; ruler = used to measure, never put in ; out = taken out), kind (brain, body, way), by, why, cut (what happened when it was silenced or left out), day (it comes out then unless twins reared without it fail ; empty for the home child's own)"""
import json, time, os; H = os.path.dirname(os.path.abspath(__file__)); L = json.load(open(H + '/parts.json', encoding='utf-8')); P = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/parts.md'
of = lambda s: [x for x in L if x['side'] == s]; esc = lambda s: s.replace('|', '/')
t = f"""# 부품 장부 ({time.strftime('%m-%d %H:%M')} 한국 시각)

창립자의 말씀: 「부품이 창발의 방식이라고 하기 좋나? 지금 부품이 몇개정도지? 부품수 제한은 있나」 (12-30 11:22) 「필요한 창발이면 상관없는데 창발을 위해 부품을 때려넣어 작동시키고 빼는건 어느정도 경계해. 과하게 부품넣고 까먹고 안 빼지 않게」 (11:32)

**가름(가).** 그 일을 시키려고 만든 부품이 없는데 살아서 생겼고, 산 것을 지우면 없어지면 창발이다. 첫날부터 되면 준 것이다. 부품은 타고난 몸이지 창발의 방식이 아니다.

## 규칙

1. **부품보다 먼저** 사는 집, 때, 부모의 버릇을 바꿔 본다. 그것이 다 진 뒤에만 부품을 생각한다.
2. **열둘을 넘지 않는다.** 막내도, 사본 한 마리도. 하나 넣으려면 하나 뺀다. 줄어드는 쪽으로만 간다. **사본에서 시험 중인 것도 모두 합쳐 열둘까지**(12-30 12:09, 가가 프로그램에 걺).
3. **한 재주만을 위한 부품은 넣지 않는다.** 수가 남아도.
4. 새로 달아 보는 것은 **달기 전에 장부에 적고 떼는 날을 함께 적는다.** 그날까지 "그것 없이 기른 쌍둥이는 못 한다"가 서지 않으면 뗀다. 미루려면 까닭과 새 날을 적고 두 이름이 서명한다. 한 번만.
5. 뗀 뒤 재주가 남는지 적는다. **남으면 아이의 것, 없어지면 부품의 것**이고, 부품의 것은 창발이라 부르지 않는다.
6. 꺼 보는 것으로는 "이 뇌는 이것에 기대어 자랐다"까지만 말한다(나). 필요한지는 없이 기른 쌍둥이만 말한다.
7. 창립자께 새 재주를 말씀드릴 때마다 부품 몇 위에 선 것인지 함께 말씀드린다.
8. 문(`room.py`)이 누가 들어갈 때마다 이 장부를 읽고 **떼는 날이 지난 것을 소리 내어 말한다.**

## 막내에게서 일하는 것 {len(of('home'))} (상한 12)

| 부품 | 어디 | 껐을 때 (어린 시절 열여섯 방, 네 태생, 억지로 하나를 집게 했을 때 .88 .88 .85 .89에서) | 다음 |
|---|---|---|---|
""" + '\n'.join(f"| {esc(x['name'])} | {x['kind']} | {esc(x['cut'])} | {esc(x['why'])} |" for x in of('home')) + f"""

## 막내의 뇌에 배선만 남은 것 (하는 일 없음)

{chr(10).join('- ' + x['name'] + ': ' + x['cut'] for x in of('dead'))}

## 사본에서만 달아 본 것 {len(of('copy'))} (떼는 날)

| 부품 | 맡은 이 | 떼는 날 | 지금 아는 것 |
|---|---|---|---|
""" + '\n'.join(f"| {esc(x['name'])} | {x['by']} | {x['day']} | {esc(x['cut'])} |" for x in of('copy')) + f"""

## 자로만 쓰는 것

{chr(10).join('- ' + x['name'] + ' (' + x['by'] + '): ' + x['cut'] for x in of('ruler'))}

## 뗀 것 {len(of('out'))}

| 부품 | 뗀 때 | 까닭 |
|---|---|---|
""" + '\n'.join(f"| {esc(x['name'])} | {x['day']} | {esc(x['cut'])} |" for x in of('out')) + '\n'
open(P, 'w', encoding='utf-8', newline='\n').write(t); print(len(t), {s: len(of(s)) for s in ('home', 'dead', 'copy', 'ruler', 'out')})
