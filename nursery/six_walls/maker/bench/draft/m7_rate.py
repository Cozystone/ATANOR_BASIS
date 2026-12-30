# ga, 10:16: "the gap to the ceiling widens, so she does not fit herself to how often they turn" does not follow: what is that gap made of?  Hands only, clean codes, turning after 1/8, 1/3 of the touches.
#   knows, told the true rate / told 1/8 (a mind that knows the rules but never fits the rate) / told 1/3 ;  names, as before / names that go back to what failed after k other touches, best k (fits the rate, knows no rules)
src = open('WORK/maker/day/exam_day.py', encoding='utf-8').read(); assert src.count('q2 = 7 / 8 * q_') == 1 and src.count('q_ / 16)') == 1
src = src.replace('q2 = 7 / 8 * q_', 'q2 = (1 - HZ) * q_').replace('q_ / 16)', 'q_ * HZ / 2)'); a = "val = torch.where(val.all(1, keepdim=True), hk, val)"; assert src.count(a) == 1
src = src.replace(a, a + "; AGO = torch.where(hk & t_[:, None], 0, AGO + 1) if v or t else torch.full((N, 3), 99, device=DEV); val = val & (AGO < BACK)"); exec(compile(src, 'exam_day', 'exec'), globals()); torch.set_num_threads(3); BACK = 999
for true, l_ in ((1 / 8, '맑'), (1 / 3, '셋')):
    if l_ != '맑': I.WORLDS[l_] = type('C' + l_, (Td.Clean,), dict(HAZ=true)); I.FLOOR[l_] = .5
    print(f'--- turning after {true:.2f} of the touches: eats'); 
    for told in (1 / 8, 1 / 3): HZ = told; print(f'   knows the rules, told {told:.2f}: {float(exam(None, "unseen", l_, 2048, hand="knows")[0][0, 0]):.3f}')
    for BACK in (999, 1, 2, 3, 4): print(f'   names, what failed counts as failed for {BACK} looks: {float(exam(None, "unseen", l_, 2048, hand="names")[0][0, 0]):.3f}', flush=True)
