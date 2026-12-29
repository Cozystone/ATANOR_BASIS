"""what the homes '^' '+' '*' pay to simple ways of living: is lying down still the best thing to do on a full belly?"""
import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5, infant2 as I, home_room as H; sys.path.insert(0, HERE); import home_more as M; torch.set_num_threads(3)
def live(k, way, n=300, T=3000):
    w = I.WORLDS[k](n, torch.Generator().manual_seed(4), True); w.floor, w.harm = .2, 1.; last = torch.full((n, 3), -1); R = torch.zeros(5)
    for t in range(T):
        w.sense(); food, harm = w.role.argmin(1), w.role.argmax(1); i = torch.arange(n); lie = torch.zeros(n, dtype=torch.bool)
        if way == 'food always': aim = food
        elif way == 'food when needed, else lie': aim, lie = food, w.store > .75
        else:      # food when needed, else round the things (the two safe ones, or all three)
            old = last.clone(); old[i, food] += 0; old = old if way.endswith('all three') else old.scatter(1, harm[:, None], 10 ** 9); aim = torch.where(w.store > .75, old.argmin(1), food)
        a = torch.where(lie, 3, (w.o == aim[:, None]).float().argmax(1)); w0 = I.whole(w.store).clone(); r = w.step(a)[0]; b = I.whole(w.store) - w0; m = ~lie; last[i[m], aim[m]] = t; R += torch.stack([I.whole(w.store).mean(), b.mean(), (r - b).mean(), lie.float().mean(), (aim == harm)[m].float().sum() / n])
    R /= T; return f'belly {R[0]:.3f} | paid a look by the belly {R[1] * 1000:+.2f}, by its own doing {R[2] * 1000:+.2f} (thousandths) | lying {R[3]:.2f}, harm {R[4]:.2f}'
for k in '^+*':
    for way in ('food always', 'food when needed, else lie', 'food when needed, else the two safe ones', 'food when needed, else all three'): print(f"'{k}' {way:42s} {live(k, way)}", flush=True)
g = torch.Generator().manual_seed(5); A = M.Liking(4, g, False); A.floor = .2; al = torch.Generator().manual_seed(6); s0 = None      # made anew at every visit it stays the same home
def run(cut):
    H.Home.LAST.clear(); g = torch.Generator().manual_seed(5); al = torch.Generator().manual_seed(6); w, L, store = None, [], torch.ones(4)
    for t in range(400):
        if w is None or (cut and t % 64 == 0): s_ = g.get_state(); w = M.Liking(4, g, False); t and g.set_state(s_); w.floor, w.harm = .2, 1.; w.came(torch.tensor([2, 0, 5, 1])); w.store = store.clone()
        w.sense(); L.append(w.step(torch.randint(0, 4, (4,), generator=al))[0].clone()); store = w.store
    return torch.stack(L)
print("'*' made anew at every visit against uncut: largest difference of what is paid", float((run(False) - run(True)).abs().max()))
