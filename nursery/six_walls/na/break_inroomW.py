# seat na, 12-30: trying to break the seat of speech's two words in my room (mouth/inroomW.py, not touched).  What does the learnt key add: same sheet, same reading backwards, but the key is (a) the raw look (b) her net never taught (c) the learnt one; other dice; codes not at right angles; noisy looks; the two words said the other way round
import os, sys; H = 'WORK/mouth'; src = open(H + '/inroomW.py', encoding='utf-8').read().replace('os.path.dirname(os.path.abspath(__file__))', repr(H)).split('for how, g_ in')[0]; exec(src)
learnt = key; raw = lambda x: F.normalize(x, dim=-1); torch.manual_seed(1); nets = [Q.Mouth2() for _ in range(2)]; untaught = [lambda x, m=m: M.nrm(torch.tanh(m.key(x))) for m in nets]; fr = RL.frame; PM0 = Q.PM
def skew(s, k, d): return F.normalize(torch.randn(s.n, k, d, generator=s.g), dim=2)
class P: pass
def go(tag, k_, pm, frame_=fr, noise=0., seeds=(5, 6, 7), g=.5):
    global key; key = k_ if not noise else (lambda x: k_(x + noise * torch.randn_like(x))); Q.PM = pm; RL.frame = frame_; out = [run(g, 'sheet', s) for s in seeds]; RL.frame = fr; Q.PM = PM0; print(f'{tag:66s}', 'heard', ' '.join('%.3f' % o['heard_pairs'] for o in out), '| first time of a pair never heard', ' '.join('%.3f' % o['first_time_of_a_never_heard_pair'] for o in out), flush=True)
N = 2000; go('learnt key', learnt, PM0); go('raw look as key', raw, 8); go('her net never taught, dice 1', untaught[0], PM0); go('her net never taught, dice 2', untaught[1], PM0)
go('codes not at right angles: learnt key', learnt, PM0, skew); go('codes not at right angles: raw look', raw, 8, skew); go('codes not at right angles: never taught', untaught[0], PM0, skew)
go('looks blurred by .2 at every look: learnt key', learnt, PM0, noise=.2); go('looks blurred by .2: raw look', raw, 8, noise=.2)
RL.frame = skew; print('codes not at right angles, two tables', run(0., 'two tables')); RL.frame = fr
