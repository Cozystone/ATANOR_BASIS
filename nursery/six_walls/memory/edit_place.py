def edit(path, pairs):
    t = open(path, encoding='utf-8').read()
    for a, b in pairs: assert t.count(a) == 1, (path, t.count(a), a[:90]); t = t.replace(a, b)
    open(path, 'w', encoding='utf-8', newline='\n').write(t)
L = 'WORK/nursery/night/live/'
edit(L + 'join_flock2.py', [
 ("c.send('up')\n", """PLACE = os.environ.get('PLACE', '')      # na's scene.py (12-30): what is in view calls back what was held there ; for each copy: '-' without it, 'M' the memories, 'MH' and the core's thought too
if PLACE.strip('-,'):
    sys.path.append('../na_check'); import scene; E_ = J.O1 + J.GV; pl_ = PLACE.split(','); SC = scene.Scene(st, {2: 'all', 5: (E_, E_ + 8)}); ON = torch.cat([torch.tensor([('H' if j_ == 0 else 'M') in x for x in pl_]).float()[:, None].expand(-1, z_) for j_, z_ in enumerate(SC.size)], 1)[:, None]; GO = torch.zeros(3, M); print('places: one table of', SC.numbers(), 'numbers a child, for ever', flush=True)
else: SC = None
c.send('up')
"""),
 ("                if KEEP and CUT and t == 0:", "                if SC: st = SC.enter(st, look[:, None], ON); GO[0 if t == 0 else 1] += SC.go[:, 0] * ON[:, 0, -1]; GO[2] += (t == 0)\n                if KEEP and CUT and t == 0:"),
 ("felt[:, None], st, OP); lp = lg.reshape(M, A)", "felt[:, None], st, OP); SC and SC.keep(st); lp = lg.reshape(M, A)"),
 ("        if got is None: break\n", "        if got is None: SC and print('places: how much was called back at the door ' + ' '.join('%.2f' % float(x) for x in GO[0] / GO[2]) + ' | at all the other looks of a visit together ' + ' '.join('%.3f' % float(x) for x in GO[1] / GO[2]), flush=True); break\n"),
 ("torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_)", "torch.save((st, store, felt, g.get_state(), torch.get_rng_state(), *((SC.state(),) if SC else ())), b_)"),
 ("st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False);", "st, store, felt, a_, b_, *sc_ = torch.load(io.BytesIO(got[1]), weights_only=False); sc_ and SC.load(sc_[0]);"),
])
edit(L + 'join_life2.py', [
 ("HAND='1' if bool(hands.any()) else '0');", "HAND='1' if bool(hands.any()) else '0', PLACE=','.join((re.search(r'@place(MH|M)', r) or ['', '-'])[1] for r in RULE)); assert CUT or not any('@place' in r for r in RULE), 'where places call back, what is learnt from must be cut at the doors (CUT=1)';"),
 ("  ..@still     the core's own links", "  ..@placeM  ..@placeMH   (needs CUT=1) na's scene.py: a place that is met again calls back the memories that were held there (H: and the core's thought) ; an organ given by us, nothing in it is learnt\n  ..@still     the core's own links"),
])
