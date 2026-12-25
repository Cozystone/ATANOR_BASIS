"""each exam word of room H: the childhood word that sounds nearest, how far it is, and what the 16 practice infants do with the exam word"""
from cheat_H import *
D_ = ((SAY[:, None] - SAY[None]) ** 2).sum(2).sqrt(); ex_ = (~HEARD).nonzero()[:, 0]; he = HEARD.nonzero()[:, 0]
print('distance between any two of the 36 words: smallest %.2f, middle %.2f' % (float(D_[~torch.eye(36, dtype=torch.bool)].min()), float(D_[~torch.eye(36, dtype=torch.bool)].median())))
R = torch.stack([by_word(infant(b), 3000, 5)[0] for b in range(4271, 4287)])      # 16 x 3 scenes x 12 words
W = Line.M; want = torch.cat([SAY, torch.ones(36, 1)], 1) @ W
for j, q in enumerate(ex_.tolist()):
    near = he[D_[q, he].argsort()[:3]]; print(f'word shape {int(Q[q, 0])} skin {int(Q[q, 1])}: nearest childhood words', ', '.join(f'({int(Q[k, 0])},{int(Q[k, 1])}) at {float(D_[q, k]):.2f}' for k in near), '| 16 infants, right by scene (food alone in shape / alone in skin / both shared):', ' '.join(f'{float(R[:, s, j].mean()):.2f} ({float(R[:, s, j].min()):.2f}-{float(R[:, s, j].max()):.2f})' for s in range(3)))
torch.save(R, 'words.pt')
