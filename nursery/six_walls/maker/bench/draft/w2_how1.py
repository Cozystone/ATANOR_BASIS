# The lead's four brains after 15,360 rooms that ask how (nursery/night/live/how1/d40.pt, births 4286 4283 4284 4285), at the table that asks how (day/table_how.py): six tables of films nobody met in one uncut life, links still, nobody speaks.
# Four rooms: clean codes always in view or the true looks of the table ; with the lamp that burns while it is closed (as they were taught) or without.  Beside: the same as born, and the YOKED twin (it opens when it opened for another life).  Every life is asked at the same looks, belly one half, nothing in the hand: any habit 1/3, TELLS 0.
# Written before (10:12): clean with the lamp .55 or more if the lead's rooms taught it at all ; at the true looks with the lamp .10 less than that ; without the lamp about 1/3, new closing (she cannot know), .40 after sliding off ; as born and yoked 1/3 +- .03.
exec(compile(open('WORK/maker/day/exam_how.py', encoding='utf-8').read(), 'exam_how', 'exec'), globals()); torch.set_num_threads(3); import time; t0 = time.time(); NB = ['4286', '4283', '4284', '4285']; HOW1 = S0 + 'nursery/night/live/how1/d40.pt'
P = {'taught how (d40)': stack([HOW1]), 'as born': stack(BIRTHS)}; print({k: len(v['where']) for k, v in P.items()})
for letter, nm in (('빛', 'clean codes, lamp'), ('켬', 'TRUE LOOKS, lamp'), ('훤', 'clean codes, no lamp'), ('굳', 'TRUE LOOKS, no lamp')):
    print('---', nm); ask_('hand: finds', how(None, letter=letter, hand='finds', n=600)[0])
    for who, p in P.items():
        r = how(p, letter=letter, n=192); [ask_(f'{who} {b}', d) for b, d in zip(NB, r)]
        if who != 'as born': O = how.opened; roll = torch.arange(O.shape[2]).view(4, 192); roll = torch.cat([roll[:, 64:], roll[:, :64]], 1); roll = roll[:, torch.randperm(192, generator=torch.Generator().manual_seed(1))].reshape(-1); y = how(p, letter=letter, n=192, sched=O[:, :, roll]); m_ = lambda k: np.mean([np.mean(d[k][0]) for d in y]); print(f"   its yoked twin: right at a new closing {m_('new'):.3f}, after sliding off {m_('slid'):.3f}, TELLS {np.mean([d['new'][2] for d in y]):+.3f} {np.mean([d['slid'][2] for d in y]):+.3f}, eats {np.mean([d['eats'] for d in y]):.3f}")
    print(f'   {time.time() - t0:.0f} s', flush=True)
