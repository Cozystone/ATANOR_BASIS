# THE HOME HALF OF STEP 11 (judge_join.json): copies of the child as it is, with her own memory of her home, links never changed, live three minutes at home (ga's home with a load, 'ㅏ'), then go out for one visit, and come back.  Called by name just after coming back, one minute, three and ten minutes later: how much worse than the copies that stayed?
# THE LINE (written at 08:36, before it ran; the judge's): one minute after coming back from the TRUE TABLE, no more than .05 below the copies that stayed.  Beside it the same outing to a room of codes ('9'), so that it can be told whether the table is to blame or going out at all.
# Two ways of being called: with the ear of home as it lives there now (mouth/ear_memory.py: the sheet pulls her hand), and by the brain alone (no ear: the word goes to her brain).  Her chance of going there (softmax, exact) and whether that is what she leans to most.  The food is put to either of the other two things (both tried).
import torch; torch.set_num_threads(3)
import sys, os, time, gc, copy, types, importlib.util as U, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); S0 = 'WORK/'; os.environ['LOAD'] = 'SHARE=.25 LONG=60 SHUT=0 ONCE=1 BUSY=4'; sys.path += [p_ for p_ in (S0 + 'life_home/rooms', S0 + 'life_home', S0 + 'maker/hand') if p_ not in sys.path]; [sys.modules.pop(k, None) for k in ('body', 'outing', 'one_child')]
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, body, outing, one_child as OC
def bring(name, path): q_ = U.spec_from_file_location(name, path); m_ = U.module_from_spec(q_); q_.loader.exec_module(m_); return m_
Em = bring('ear_memory', S0 + 'mouth/ear_memory.py'); G_ = globals(); DICE, EACH = G_.get('DICE', 51), G_.get('EACH', 24); ARMS = ['stays at home', 'the true table', 'a room of codes']; N = EACH * len(ARMS); arm = torch.arange(N) // EACH; HOME = G_.get('HOME', 'ㅏ'); H.Home.LAST = {}
Z = torch.load(S0 + 'maker/life_now.pt', map_location='cpu', weights_only=False); OP = 1901858568; P0 = {k: v.float() for k, v in J.load([Z['brain']]).items()}; g = torch.Generator().manual_seed(DICE); torch.manual_seed(DICE); she = OC.Being(J, OP, P0, 1, N, seed=DICE); she.st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']); she.felt = Z['felt'].float().repeat(N, 1); store = Z['store'].float().repeat(N); EAR = she.ear = Em.Ear(N, she.dev, raw=False, lamp='ours'); t0 = time.time(); known = set()
B = body.Body(EACH, DICE, grown='body_g5.pt', who=[i % 4 for i in range(EACH)], cap=1, pairs=1); B.frozen = True; outing.new_eye(B); E = outing.Ears(EACH); Table = outing.outing(B, E); at = torch.where(arm == 1)[0]
def rooms(where):      # where: a letter for each arm -> the rooms, as his flock makes them
    ws = []
    for k in dict.fromkeys(where):
        ix = torch.cat([torch.where(arm == a)[0] for a, x in enumerate(where) if x == k]); w = Table(len(ix), g, True) if k == 'T' else I.WORLDS[k](len(ix), g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, store[ix].clone()
        if hasattr(w, 'came'):
            w.came(ix); nw = torch.tensor([j not in known for j in ix.tolist()]); known.update(ix.tolist())
            if nw.any(): w.role[nw], w.o[nw], w.mean[nw], w.heard[nw] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])
        ws.append((ix, w))
    return ws
def live(ws, looks):
    el = torch.ones(N); [el.__setitem__(ix, 1.24) for ix, w in ws if hasattr(w, 'pull')]; belly = 0.
    for _ in range(looks): L = she.look(ws, el=el); belly = belly + L.belly / looks
    for ix, w in ws: store[ix] = w.store.float()
    return belly
def called(ws):      # all at home: the food is put to another thing and its name is spoken; nothing of this stays
    (ix, w), = ws; kw = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in w.__dict__.items()}; hs = copy.deepcopy(she.keep()); out = []
    for ear in (True, False):
        for r in (1, 2):
            new = (w.role.argmin(1) + r) % 3; w.do('feed', new); w.do('call', new); w.under = torch.zeros_like(w.under); w.told = torch.zeros_like(w.told); she.ear = EAR if ear else None; L = she.look(ws, polite=True); it = (w.o == new[:, None]).float(); pr = L.lg.softmax(1)
            out.append(torch.stack([(pr[:, :3] * it).sum(1), (w.met == new).float(), pr[:, 3], (L.own_lg.softmax(1)[:, :3] * it).sum(1)])); w.__dict__.update({k: (v.clone() if torch.is_tensor(v) else v) for k, v in kw.items()}); she.ear = EAR; she.back(copy.deepcopy(hs))
    return torch.stack(out).view(2, 2, 4, N).mean(1)      # ear x (chance, goes, rests, the brain's own chance) x lives
def tell(when, C):
    for a, nm in enumerate(ARMS): m = arm == a; print(f"{when:28s} {nm:18s} | with the ear of home: goes there {C[0, 1, m].mean():.2f} (its chance {C[0, 0, m].mean():.2f}, sure to {C[0, 0, m].std() / m.sum() ** .5:.2f}), rests {C[0, 2, m].mean():.2f} | the brain alone: goes there {C[1, 1, m].mean():.2f} (its chance {C[1, 0, m].mean():.2f}, sure to {C[1, 0, m].std() / m.sum() ** .5:.2f}), rests {C[1, 2, m].mean():.2f} | belly {store[m].mean():.2f} | heeds {EAR.heeds.reshape(N, -1)[m].mean():.1f} | {time.time() - t0:.0f} s", flush=True)
print('lives', N, '| home', HOME, os.environ['LOAD'], '| brain', os.path.basename(str(Z['brain'])), '| dice', DICE, flush=True); h3 = [HOME] * 3
for _ in range(3): ws = rooms(h3); live(ws, 64)
ws = rooms(h3); live(ws, 1); tell('before going out', called(ws)); live(ws, 63); ws = rooms([HOME, 'T', '9']); b_ = live(ws, 64); T_ = [w for _, w in ws if hasattr(w, 'pull')][0]; print(f'the outing | belly {" ".join(f"{float(b_[arm == a].mean()):.2f}" for a in range(3))} | at the table: {body.tale([T_.count], EACH)[:420]} | trust {E.T.ear.mean():.2f} | {time.time() - t0:.0f} s', flush=True)
ws = rooms(h3); live(ws, 1); tell('just back', called(ws)); live(ws, 63); ws = rooms(h3); live(ws, 1); tell('one minute later (THE LINE)', called(ws)); live(ws, 63)
for _ in range(1): ws = rooms(h3); live(ws, 64)
ws = rooms(h3); live(ws, 1); tell('three minutes later', called(ws)); live(ws, 63)
for _ in range(6): ws = rooms(h3); live(ws, 64)
ws = rooms(h3); live(ws, 1); tell('ten minutes later', called(ws))
