# puts the passage on pieces into the judge (12-30 07:40)
import os
j = open('judge_s2_before_pieces.py', encoding='utf-8', newline='').read(); crlf = j.count('\r\n'); lf = j.count('\n'); print('line ends', crlf, 'of', lf); j = j.replace('\r\n', '\n'); assert '\r' not in j
new = '''def told(two, out, say=print):      # only after the verdict: which kinds they were, what they are made of, and what may be said of it (the lead's word of 12-30 07:02; pieces.json was written before the draw)
    P = json.load(open(f'{HERE}/pieces.json', encoding='utf-8')); child = {k: P[k] for k in CH if 'by' in P.get(k, {})}; KO = {'shape': '모양', 'colour': '빛깔', 'whole look': '생김새 전부', 'place': '자리', 'lamp': '등불', 'sound': '소리', 'sound before': '앞 소리', 'how unlike the others': '남과 다름'}; ko = lambda x: '·'.join(KO[c] for c in x); R3 = json.load(open(f'{HERE}/knower.json', encoding='utf-8')) if os.path.exists(f'{HERE}/knower.json') else {}; news = {}
    for nm, k in zip('XY', two):
        q = P[k]; by = q['by']; whole = [c for c in child if set(child[c]['by']) == set(by)]; each = {c: [r for r in child if c in child[r]['by']] for c in by}; strange = [KO[c] for c in by if not each[c]]; many = [r for r in child if len(child[r]['by']) >= len(by)]; g = out[f'one {nm}']['gain']; b = float(out.get(f'birth {nm}', float('nan')))
        if q['turns'] and not any(c['turns'] for c in child.values()): strange.append('살다가 바뀜')
        if q['crossed'] > .05 and not any(c['crossed'] > .05 for c in child.values()): strange.append('엇갈린 손')
        if q['turned'] > .05 and not any(c['turned'] > .05 for c in child.values()): strange.append('살다가 엇갈리는 손')
        if len(by) >= 3 and not many: strange.append(f'실마리 {len(by)}개를 한꺼번에 묶는 일')
        news[nm] = strange; say(f'  {nm} = 방 {k} ({q["is"]}): 값을 정하는 것 {ko(by)} | 살다가 바뀌나 {"예" if q["turns"] else "아니오"} | 손이 엇갈리나 {q["crossed"]:.2f}, 살다가 {q["turned"]:.2f} | 어린 시절에 같은 묶음을 산 방 {" ".join(whole) or "없음"}; 낱낱: ' + ', '.join(f'{KO[c]} {"".join(each[c]) or "없음"}' for c in by) + f'; 같은 수를 묶는 방 {"".join(many) or "없음"}')
        say(f'     말할 수 있는 것: "한 번도 {"안 겪은 조각(" + ", ".join(strange) + ")을" if strange else "안 산 섞임을" if not whole else "안 산 방을(조각의 묶음은 어린 시절에도 있었음)"} {"배웠다" if out[f"one {nm}"]["stands"] else "못 배웠다"}"' + (f' | 자리의 몇 할: 태어나서 {b:.2f}, 다 아는 이 {R3[k]:.2f}, 오름 {g:+.3f} = 자리의 {g / max(R3[k] - b, 1e-3):.2f}' if k in R3 and b == b else ''))
    a, b = (P[k] for k in two); common = [KO[c] for c in a['by'] if c in b['by']] + (['살다가 바뀜'] if a['turns'] and b['turns'] else []) + (['엇갈린 손'] if min(a['crossed'], b['crossed']) > .05 else []) + ([f'실마리 {len(a["by"])}개를 묶는 일'] if len(a['by']) == len(b['by']) > 1 else [])
    say('  둘이 나눠 가진 조각: ' + (', '.join(common) + '. 그러니 "갈수록 빨리"가 나와도 그 조각을 먼저 배운 덕일 수 있다(배우는 법이 나아졌다는 말이 아니다)' if common else '없음')); say('  조각은 표로 잰 것이라 어림이다(열에 하나는 틀릴 수 있다). 이 표는 뽑기 전에 적어 두었다: na_check/pieces.json')
    if not DRESS and os.path.exists(f'{HERE}/dress_verdict.json'): d = json.load(open(f'{HERE}/dress_verdict.json')); say('  총연습 ' + ' '.join(f'{d["one " + n]["gain"]:+.3f}' for n in 'XY') + ' -> 뽑힌 방 ' + ' '.join(f'{out["one " + n]["gain"]:+.3f}' for n in 'XY') + ' (방마다 평균 오름). 앞의 것보다 뒤의 것이 작으면, 고르며 맞춘 만큼 줄어든 것이다')
    return news
def names():      # who X and Y were: read only when the verdict stands in its file
    if os.environ.get('PRACTICE_ROOMS'): return list(os.environ['PRACTICE_ROOMS'])
    import base64; return json.loads(base64.b64decode(open(f'{HERE}/drawn.txt').read()[::-1]))['kinds']
'''
a = "if HOW == 'test':\n"; assert j.count(a) == 1; j = j.replace(a, new + a)
b = "out = judge(X, last, who); low = starved()"; assert j.count(b) == 1; j = j.replace(b, "out = judge(X, last, who); out.update({f'birth {k}': float(last['birth'][k]) for k in 'XY'}); low = starved()")
c = "json.dump(out, open(f'{HERE}/{TAG}_verdict.json', 'w'), indent=1)"; assert j.count(c) == 1; j = j.replace(c, c + "\n    if not TRY or os.environ.get('PRACTICE_ROOMS'): out['made of'] = told(names(), out); json.dump(out, open(f'{HERE}/{TAG}_verdict.json', 'w', encoding='utf-8'), indent=1)")
compile(j, 'judge', 'exec'); open('judge_s2.new', 'w', encoding='utf-8', newline='').write(j.replace('\n', '\r\n') if crlf > lf / 2 else j); os.replace('judge_s2.new', 'judge_s2.py')
s = open('pieces_before_0735.py', encoding='utf-8', newline='').read(); cr2 = s.count('\r\n'); s = s.replace('\r\n', '\n')
def R(a, b, k=1):
    global s; assert s.count(a) == k, (a[:80], s.count(a)); s = s.replace(a, b)
R("import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO;", "import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO, rooms3;")
R("LIVED = 'yIL892ADGHKNPRJm';", "LIVED = 'yIL892ADGHKNPRJm'; CLUE = dict(zip((RL.S, RL.C, RL.P, RL.L_, RL.N_, RL.B_), ('shape', 'colour', 'place', 'lamp', 'sound', 'sound before'))); THREE = {**rooms3.PRACTICE3, **rooms3.CLOSED3};")
R("for k in (ONLY or [k for k in I.WORLDS if ord(k) < 0x2000 and k != '~']):\n    try: out[k] = pieces(k, N)", "for k in (ONLY or [k for k in I.WORLDS if (ord(k) < 0x2000 or k in THREE) and k != '~']):\n    try:\n        out[k] = pieces(k, N)\n        if k in THREE: out[k]['by'] = [CLUE[c] for c in I.WORLDS[k].three]      # here it is known from how the room is made: a table of three clues fills too slowly to be told from a table of two")
compile(s, 'pieces', 'exec'); open('pieces.new', 'w', encoding='utf-8', newline='').write(s.replace('\n', '\r\n') if cr2 > s.count('\n') / 2 else s); os.replace('pieces.new', 'pieces.py'); print('both written')
