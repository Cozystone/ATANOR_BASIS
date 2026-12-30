# After the day at the table (day/T1: 49,152 looks = 23 hours of a second a look; links changing by life's and memory's rule; lines written 09:30-10:00 before anything of it was seen).  Exam: tables of film scenes no brain ever met (day/unseen.npz), nobody speaks, one uncut life over three tables, 128 lives a copy.  Four births each:
#   A 상  lived at the table      B 맑  the same rules and hand, three clean codes always in view      C 제  the table, what a touch brings is by lot, as full a life      D  as A, but before that 1.4 days at the home of coloured things (life_home/day1)
# All four live hungrier than they are examined: .13 of the belly a look instead of .07 (09:38, before the day began: at .07 the belly is over .9 at four looks in ten and a wrong reach costs nothing there).
# LINES (main 09:21, ga's two 09:17, the lead 09:24):
#   1  A eats .05 more than as born, all four births            2  A goes again to what has just failed .15 or less, and to the only one left .60 or more
#   3  A eats more than the note that never rests               4  childhood .02 at most below birth (read off T1's log), no room more than .05
#   5  A's gain over birth is above B's and above C's in all four births: the table taught it, not any day, and what fed her with reason, not mere fullness
#   6  received more, receives better (life's word; written 09:32, the day not yet begun: still at the door): D's rise over its own start, mean of the exams after 1, 2 and 4 of the 8 parts, is larger than A's in all four births.  Beside it, no line: D and A at the end.
exec(compile(open('WORK/maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), globals()); torch.set_num_threads(3); import time; t0 = time.time(); TAG = globals().get('TAG_', 'T1'); PARTS_ = globals().get('PARTS_', (1, 2, 4, 8)); N_ = globals().get('N_', 256); BANKS_ = globals().get('BANKS_', ((globals().get('BANK_', 'unseen'), '상'), ('see', '맑'))); HERE_ = S0 + 'maker/day/'
ARM = ['A the table', 'B clean codes', 'C table, food by lot', 'D home first, then table']; NB = ['4286', '4283', '4284', '4285']; START = [f for b in NB for f in (*[S0 + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt'] * 3, HERE_ + f'home_{b}.pt')]
for bank, letter in BANKS_:
    if not os.path.exists(HERE_ + bank + '.npz'): print('no such tables yet:', bank); continue
    beside(bank, letter=letter); r0, _ = exam(stack(START), bank, letter, n=N_); k0 = exam.curve; RISE = []
    for d in PARTS_:
        f = HERE_ + f'{TAG}/d{d}.pt'
        if not os.path.exists(f): print('not lived yet:', f); continue
        r, c = exam(stack([f]), bank, letter, n=N_); k1 = exam.curve; RISE.append((d, (r - r0)[:, 0])); print(f'after {d / 8.33:.2f} of a day | {time.time() - t0:.0f} s')
        for a in range(4): q, q0 = r[a::4], r0[a::4]; line(f'   {ARM[a]}, at the start', q0.mean(0)); line(f'   {ARM[a]}, now', q.mean(0)); print('        how soon into a new table (looks 1-4, 5-8, 9-16, 17-32, 33-64): at the start ' + curve(k0[a::4]) + ' | now ' + curve(k1[a::4])); print('        eats more by birth ' + ' '.join(f'{float(x):+.3f}' for x in (q - q0)[:, 0]) + ' | again ' + ' '.join(f'{float(x):.2f}' for x in q[:, 4]) + ' | left ' + ' '.join(f'{float(x):.2f}' for x in q[:, 5]) + ' | eats ' + ' '.join(f'{float(x):.3f}' for x in q[:, 0]), flush=True)
    if RISE: Z = torch.stack([x for d, x in RISE if d <= 4]).mean(0); print('LINE 6, rise in eating over their own start, mean of the first parts, by birth: A ' + ' '.join(f'{float(x):+.3f}' for x in Z[0::4]) + ' | D ' + ' '.join(f'{float(x):+.3f}' for x in Z[3::4]) + ' | B ' + ' '.join(f'{float(x):+.3f}' for x in Z[1::4]) + ' | C ' + ' '.join(f'{float(x):+.3f}' for x in Z[2::4]), flush=True)
