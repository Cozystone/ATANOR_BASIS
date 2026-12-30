# ga, 10:07 (1): the clean room is a room she grew up in: "she knows what the table asks" may only say "she grew up in rooms of this rule".  The same three clean codes, but the three turn about after one touch in THREE (childhood and table: one in eight), or never.  Hands beside, the one that knows is told the true rate.
# Written before (10:18): one in three: she loses more than the names hand (she was raised to stay): brain over names hand under .95 (at one in eight 1.01) ; never: 1.0.
src = open('WORK/maker/day/exam_day.py', encoding='utf-8').read(); assert src.count('q2 = 7 / 8 * q_') == 1 and src.count('q_ / 16)') == 1
src = src.replace('q2 = 7 / 8 * q_', 'q2 = (1 - HZ) * q_').replace('q_ / 16)', 'q_ * HZ / 2)'); exec(compile(src, 'exam_day', 'exec'), globals()); torch.set_num_threads(3); P = stack(BIRTHS); import time; t0 = time.time()
for HZ, l_ in ((1 / 8, '맑'), (1 / 3, '셋'), (0., '늘')):
    if l_ != '맑': I.WORLDS[l_] = type('C' + l_, (Td.Clean,), dict(HAZ=HZ)); I.FLOOR[l_] = .5
    print(f'--- clean codes, all three turn after {HZ:.2f} of the touches   {HEAD}'); H_ = {h: exam(None, 'unseen', l_, 1024, hand=h)[0][0] for h in ('lot', 'note', 'names', 'knows')}; [line('   hand: ' + h, r) for h, r in H_.items()]
    r = exam(P, 'unseen', l_, 256)[0]; [line(f'   as born {b}', r[m]) for m, b in enumerate((4286, 4283, 4284, 4285))]; print(f'   brain over names hand {float(r[:, 0].mean() / H_["names"][0]):.3f}, over note {float(r[:, 0].mean() / H_["note"][0]):.3f}, over the ceiling {float(r[:, 0].mean() / H_["knows"][0]):.3f}   {time.time() - t0:.0f} s', flush=True)
