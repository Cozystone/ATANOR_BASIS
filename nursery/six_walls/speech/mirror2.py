import sys; exec(open('WORK/mouth/mirror1.py', encoding='utf-8').read().split("for name, st in (")[0])
print('order now', Zl['o'].tolist(), 'food', int(Zl['role'][0].argmin()), 'belly', float(Zl['store'][0]), 'felt', np.round(Zl['felt'][0], 2).tolist(), 'heard', Zl['heard'], 'looks', Zl['looks'])
def by_order(st, snd, belly, lamp, felt):      # snd m x 8 -> m x 6 x 4 (three things, rest)
    global LAMP
    LAMP = lamp; m = len(snd); o = np.tile(O6, (m, 1)); n = len(o); lg, _ = beat(LOOK[o], np.full(n, belly, np.float32), np.repeat(snd, 6, 0), np.repeat(felt, n, 0).astype(np.float32), tuple(np.repeat(x, n, 0) for x in st)); p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return np.concatenate([np.stack([(p[:, :3] * (o == k)).sum(1) for k in range(3)], 1), p[:, 3:]], 1).reshape(m, 6, 4)
W12 = un(R.mean(1) - OFF); f = lambda x: ' '.join('%.2f' % v for v in x)
for tag, felt in (('felt as saved', Zl['felt']), ('felt nothing', np.zeros((1, 17)))):
    for belly in (1., .3):
        a = by_order(own, W12[HW], belly, 1., felt); z = by_order(own, np.zeros((1, 8), np.float32), belly, 0., felt)[0]; print(tag, 'belly', belly)
        for q, o in enumerate(O6): print('   order', o.tolist(), '| nothing sounds:', f(z[q]), '| called red:', f(a[0, q]), '| blue:', f(a[1, q]), '| yellow:', f(a[2, q]))
