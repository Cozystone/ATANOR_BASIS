import sys, os; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836'); os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot, roomTie, three_clues; A = I.A; N = 300
for k in (sys.argv0 if hasattr(sys, 'argv0') else 'wpkr㊀y892ADGHKNPRJmL'):
  for HID in (False, True):
    x = I.WORLDS[k](N, torch.Generator().manual_seed(5), HID); x.floor, x.harm, x.room, x.wide = .2, 1., k, N; g = torch.Generator().manual_seed(1); d = n = al = z = sz = 0.; w0 = getattr(x, 'wire', None)
    for t in range(64):
        x.sense(); a = torch.randint(0, 4, (N,), generator=g); r, e, ok, pr, _ = x.step(a); s = (x.savour if hasattr(x, 'savour') else r).float(); on = (a < 3) & x.alive; d += float(((e != a) & on).sum()); n += float(on.sum()); al += float(x.alive.float().mean()) / 64; z += float(((e < 3) & (a == 3)).sum()); sz += float(((s == 0) & on).sum())
    print(k, 'exam' if HID else 'lived', 'hand', None if w0 is None else ('as given' if bool((x.wire == torch.arange(A)).all()) else 'its own: ' + str(x.wire[:3].tolist())), f'| touches that lead elsewhere {d / max(n, 1):.3f}, rests that touch {z:.0f}, touches without any taste {sz / max(n, 1):.3f}, alive {al:.2f}')
