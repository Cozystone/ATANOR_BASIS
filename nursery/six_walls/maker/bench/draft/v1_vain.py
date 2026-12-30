# seat maker, 11:06: a hand that went to a place and met nothing: until now the table wrote that as 'I rested' (e = 3: life found today that this number is the mark of a rest).  In the childhood rooms e stays the place, and what is felt is nought.  Does it matter at the plain table (what feeds, not how)?  Same dice, same tables, four births, true looks nobody met.
src = open('WORK/maker/day/exam_day.py', encoding='utf-8').read(); a = "felt = J.felt_of(look, e, a, sv, al.float())"; assert src.count(a) == 1
exec(compile(src.replace(a, a + "; v_ = VAIN & (a < K) & (e == K) & there[ix, a.clamp(max=2)]; NV[0] += int(v_.sum()); NV[1] += int((a < K).sum()); felt[v_, 8:12] = torch.eye(A, device=DEV)[a[v_]]"), 'exam_day', 'exec'), globals()); torch.set_num_threads(3); P = stack(BIRTHS); NV = [0, 0]
print(HEAD)
for bank_, seed in (('unseen', 5), ('unseen', 6)):
    R = {}
    for VAIN in (False, True):
        NV[:] = [0, 0]; R[VAIN], _ = exam(P, bank_, n=512, seed=seed); c_ = exam.curve; line(('went there and felt nothing' if VAIN else 'I rested (as it was)') + f' dice {seed}', R[VAIN].mean(0)); print('      by birth, eats', ' '.join(f'{float(x):.3f}' for x in R[VAIN][:, 0]), f' curve {curve(c_)}', f'  marked {NV[0] / max(1, NV[1]):.3f} of the reaches', flush=True)
    print('   more:', ' '.join(f'{float(x):+.4f}' for x in (R[True] - R[False])[:, 0]), flush=True)
