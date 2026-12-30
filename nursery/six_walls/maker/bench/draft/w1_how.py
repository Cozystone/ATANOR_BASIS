# The table that asks HOW (day/table_how.py), true looks of tables of films nobody met, six tables in one uncut life, nobody speaks: hands that know what feeds, the four births as born, and after 1.4 days at the home with the glass (life_home/day1, arm of order), and after a day at the table that asks only what (T1, arm A).  Written before (10:20): as born and after either day, first act right at the 5th to 12th closing .33 +- .05 and TELLS 0 +- .03: nobody has ever been asked how.
exec(compile(open('WORK/maker/day/exam_how.py', encoding='utf-8').read(), 'exam_how', 'exec'), globals()); torch.set_num_threads(3); import time; t0 = time.time(); DH = S0 + 'maker/day/'
for h in ('again', 'leave', 'other', 'finds'): say('hand: ' + h, how(None, hand=h, n=768)[0])
NB = ['4286', '4283', '4284', '4285']; SETS = [('as born', BIRTHS, 1, 0), ('home 1.4 days', [DH + f'home_{b}.pt' for b in NB], 1, 0)]
if os.path.exists(DH + 'T1/d8.pt'): SETS.append(('a day at the table', [DH + 'T1/d8.pt'], 4, 0))
for nm, files, step_, off in SETS:
    p = stack(files); p = {k: v[off::step_] for k, v in p.items()} if step_ > 1 else p; r = how(p, n=192)
    for b, d in zip(NB, r): say(f'{nm} {b}', d)
    print(f'   {time.time() - t0:.0f} s', flush=True)
