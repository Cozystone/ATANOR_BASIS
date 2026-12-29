"""The home with a mouth (12-30, speech): made from parent/home.py at start, which stays as it is; for COPIES of the life only.   python home_talk.py LIFE_COPY PORT     env: BEAT=.05 seconds a look (1 = real time), STOP=N looks and out
New:  her mouth beside her brain (12-30 05:25: speech_mouth.py, loaded by its full path, the least mouth: what = what her hand wants most, its name = what she heard with the touch, when = six numbers that go on changing by her own belly; SIX='...' where they start; not one old link changes) | what is handed to her is written down as 'kept still', and she hears herself (without the lamp, if nothing else sounds) | hold: she is taken in somebody's arms, sees the three things and cannot reach them | give: a thing is put into her hand | GET /voice?i=K one call of hers as sound.
Whoever holds her hears only her voice.  What the page writes beside it is what an ear like hers makes of the sound; nothing is handed over by the program itself unless somebody asked for that (act 'answer' on: a listener who hands over what the sound comes near to)."""
import sys, os, io, wave; HERE = os.path.dirname(os.path.abspath(__file__)); NUR = 'WORK/nursery'; LIFE_ = os.path.abspath(sys.argv[1]).replace('\\', '/'); PORT_ = int(sys.argv[2]); assert os.path.basename(LIFE_) != 'life.pt' and PORT_ != 8786, 'copies only'; BEAT, STOP = float(os.environ.get('BEAT', 1)), int(os.environ.get('STOP', 0))
src = open(NUR + '/parent/home.py', encoding='utf-8').read()
def r(a, b, k=1):
    global src; assert src.count(a) == k, (a[:90], src.count(a)); src = src.replace(a, b)
r("BRAIN = sys.argv[1] if len(sys.argv) > 1 else 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; PORT = 8786; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(HERE)); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']", f"BRAIN = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; PORT = {PORT_}; HERE = {HERE!r}; os.chdir({NUR!r}); sys.path[:0] = ['fast9', '.', 'body', HERE]; sys.argv = ['x', '-']; VOICE = []; MOUTH = {{}}")
r("LIFE = 'parent/life.pt'", f"LIFE = {LIFE_!r}")
r("open('parent/diary.jsonl', 'a'", "open(LIFE + '.diary.jsonl', 'a'")
r("import torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk", "import torch, plain_5 as J, infant2 as I, room8n as R8, eye8, numpy as np, glob, re, ear as Ea, importlib.util as U_; q_ = U_.spec_from_file_location('speech_mouth', os.path.join(HERE, 'speech_mouth.py')); Sp = U_.module_from_spec(q_); q_.loader.exec_module(Sp); FS = [(int(re.search(r'_w(\\d+)_', f)[1]), f) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]")
r("V = talk.voices()[1];", "V = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) for w_, f in FS if w_ == k]) @ Ea.MIX[:, :8] for k in range(12)]), dtype=torch.float32, device=DEV);")
r("met, looks, habit, quiet_ = None, 0, True, 0;", "met, looks, habit, quiet_ = None, 0, True, 0; organ = Sp.Mouth(p, int(os.environ.get('DICE', time.time())), six=os.environ.get('SIX', Sp.GROWN) or None); gain, mine = 0., None; cover = None; FULL = [[Ea.shape(Ea.load(f)) for w_, f in FS if w_ == k] for k in range(12)]; held, answer, gives, off = False, False, None, (20 * M0 + 60 * torch.zeros(8, device=DEV)) / 80;")
r("w.role, w.o, w.store = z['role'], z['o'], z['store'];", "w.role, w.o, w.store = z['role'], z['o'], z['store']; 'mouth' in z and organ.wake(z['mouth']);")
r("            elif q['act'] == 'swap':", "            elif q['act'] == 'hold': held = bool(q.get('on')); note('hold', who=q['who'], on=held)\n            elif q['act'] == 'answer': answer = bool(q.get('on')); note('answer', who=q['who'], on=answer)\n            elif q['act'] == 'give' and k is not None: gives = (k, q['who'])\n            elif q['act'] == 'cover': cover = None if k is None or cover == k else k; note('cover', who=q['who'], thing=COL[cover] if cover is not None else None)\n            elif q['act'] == 'swap':")
r("w.sense(); snd = torch.zeros(1, 8, device=DEV)", "w.sense(); true_ = w.look.clone(); snd = torch.zeros(1, 8, device=DEV)\n        if cover is not None: w.look = w.look.clone(); w.look[0, w.o[0].tolist().index(cover)] = 0.      # under a cloth: nothing to the eye, but it is still there for the hand")
r("        if said is None and habit and met is not None:", "        full = np.zeros(128)\n        if said is None and habit and met is not None:")
r("if said is not None: x = V[WID[said], int(torch.randint(0, 9, (1,), generator=g, device=DEV))];", "if said is not None: q_ = int(torch.randint(0, 9, (1,), generator=g, device=DEV)); x = V[WID[said], q_]; full = FULL[WID[said]][q_];")
r("k_ = min(sum(heard), 60); x = x - (20 * M0 + k_ * mean[known].mean(0)) / (20 + k_);", "k_ = min(sum(heard), 60); off = (20 * M0 + k_ * mean[known].mean(0)) / (20 + k_); x = x - off;")
r("a = lg.reshape(1, 4).argmax(1); ", """a = lg.reshape(1, 4).argmax(1); sound = organ.look(st[0], lg, w.look, felt, float(w.store), snd, full, gain, own=own); word = None; mine = None if sound is None else organ.echo(off)
        if sound is not None:
            c_ = None if mine is None else f_.cosine_similarity(mine[None], torch.stack([V[WID[i]].mean(0) - off for i in range(3)]).cpu(), dim=1); word = int(c_.argmax()) if c_ is not None and float(c_.max()) > .6 else None
            with LOCK: VOICE.append(sound); del VOICE[:-200]; MOUTH['n'] = MOUTH.get('n', 0) + 1
            if answer and held and gives is None and word is not None: gives = (word, 'listener')
        given = gives; gives = None; o_ = w.o[0].tolist(); empty = held and given is None
        if given is not None: a = torch.tensor([o_.index(given[0])], device=DEV)
        elif held: a = torch.full((1,), 3, device=DEV)
        """)
r("felt = J.felt_of(look, e, a, w.savour, al);", "felt = J.felt_of(true_, e, torch.full_like(a, 3) if held else a, w.savour, al); gain = float(I.whole(w.store)) - whole_;")      # in arms her own act is 'kept still', whatever is put into her hand
r("r, e, *_ = w.step(a);", "whole_ = float(I.whole(w.store)); r, e, *_ = w.step(a);")
r("        lg, v, _, st = J.beat(", "        own = said is None and mine is not None\n        if own: snd = mine[None].to(DEV)\n        lg, v, _, st = J.beat(")
r("        if call: note('call'", "        if sound is not None: note('says', word=WORD[word] if word is not None else '?', thing=COL[word] if word is not None else None, held=held, belly=round(float(w.store), 2), voice=MOUTH['n'])\n        if given is not None: note('give', who=given[1], thing=COL[given[0]], fed=given[0] == feeds)\n        if call: note('call'")
r("call=call, alive=", "call=call, held=held, answer=answer, cover=COL[cover] if cover is not None else None, pictured=bool(getattr(organ, 'pictured', False)) if sound is not None else False, voices=MOUTH.get('n', 0), six=[round(float(x), 2) for x in organ.v.th[0]], calls=(WORD[word] if word is not None else '?') if sound is not None else '', alive=")
r("o=w.o, store=w.store), LIFE", "o=w.o, store=w.store, mouth=organ.sleep()), LIFE")
r("        time.sleep(max(0, 1 - (time.time() - t0)))", f"        if {STOP} and looks >= {STOP}: os._exit(0)\n        time.sleep(max(0, {BEAT} - (time.time() - t0)))")
r("        s.out(open(os.path.join(HERE, 'home.html'), 'rb').read(), 'text/html')", """        if u.path == '/voice':
            i = int(parse_qs(u.query).get('i', ['0'])[0])
            with LOCK: k = len(VOICE) - (MOUTH.get('n', 0) - i); x = VOICE[k] if 0 <= k < len(VOICE) else None
            if x is None: return s.send_error(404)
            b = io.BytesIO(); v = wave.open(b, 'wb'); v.setnchannels(1); v.setsampwidth(2); v.setframerate(16000); v.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()); v.close(); return s.out(b.getvalue(), 'audio/wav')
        s.out(open(os.path.join(HERE, 'home_talk.html'), 'rb').read(), 'text/html')""")
r("'thing': q.get('thing'), 'on': q.get('on')}", "'thing': q.get('thing'), 'on': q.get('on')}")
r("import sys, os, json, time, threading;", "import sys, os, io, wave, json, time, threading;")
exec(compile(src, 'home_talk', 'exec'), {'__name__': '__main__', '__file__': __file__})
