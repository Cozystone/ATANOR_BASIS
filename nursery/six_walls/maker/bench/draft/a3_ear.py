import sys, time, os, numpy as np, torch
S0 = 'WORK/'; sys.path[:0] = [S0 + 'maker/ear', S0 + 'audit/senses']; sys.modules.pop('voice_ear', None); import voice_ear as Ve; say = lambda *x: print(*x, flush=True); t0 = time.time()
q = np.load(S0 + 'maker/ear/voices_one.npz'); Wd = Ve.words(); D = q['shape']; say('ready', round(time.time() - t0), 's | eight straight lines', round(Ve.three(q['z'], Wd[3], Wd[4], Wd[6]), 3), '| 128 numbers', round(Ve.three(D - D[q['ok']].mean(0), Wd[3], Wd[4], Wd[6]), 3)); X = Ve.sample(Wd[0], Wd[1], Wd[2]).flatten(1).numpy(); say('the whole new picture (24 x 40)', round(Ve.three(X, Wd[3], Wd[4], Wd[6]), 3))
import real_brain as Rb; word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(Wd[6])
def line(name, z): Rb.tell(name, Rb.go(V=Rb.table(torch.from_numpy(z.astype(np.float32)), word, who, ok, q['exam_words'])))
line('the whole line: eight straight lines', q['z'])
for share, dice in ((0., 1), (.4, 1)):
    say(f'-- share of names from two people {share}'); net, z, _ = Ve.learn(3000, dice, share, say=say); torch.save(net.state_dict(), S0 + f'maker/ear/voice_{dice}_{int(share * 10)}.pt'); np.save(S0 + f'maker/ear/voice_{dice}_{int(share * 10)}_codes.npy', z); line(f'the whole line: voice ear, share {share}', z)
