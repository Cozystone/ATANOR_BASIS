from cheat_H import *
if __name__ == '__main__':
    for w in (.7, .8, .9, 1.1, 1.25, 1.5): say(f'rote, width {w}', room_H(mk(Rote, width=w), N, SEED))
    print('\nby word: right at the first hearing where the deciding half is the SHAPE sound (food alone in its shape, or both shared) and the SKIN sound; twelve exam words; counts about', end=' ')
    def show(name, b, n):
        r, t, q = by_word(b, n, SEED); print(f'{name:34s} per word, lowest of the three scenes:', ' '.join(f'{x:.2f}' for x in r.amin(0).tolist()), f'| words above .55: {int((r.amin(0) > .55).sum())} of {r.shape[1]} | words above .50: {int((r.amin(0) > .5).sum())} | lowest word {float(r.amin()):.2f} | per scene lowest', ' '.join(f'{x:.2f}' for x in r.amin(1).tolist()), f'| fewest questions a cell {int(t.min())}', flush=True); return q
    q = show('shape half, and ONE skin of six', mk(Half, skins=(0,)), 8000); print('words (shape, skin):', q.tolist())
    show('rote, width 1', mk(Rote, width=1.), 8000); show('one matrix', Line, 8000); show('half', Half, 8000)
    for b in range(4271, 4287): show(f'practice infant {b}', infant(b), 4000)
