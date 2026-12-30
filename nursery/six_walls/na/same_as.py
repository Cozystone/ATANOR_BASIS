"""is the exam in the mended rooms, with the hand's feeling switched off, the old exam to the last number? (seat na, 12-30 11:48)"""
import torch; a, b, c = (torch.load(f'same_{x}.pt', map_location='cpu', weights_only=False) for x in ('old', 'new0', 'new1')); d = lambda x, y: {k: float((o[k].double() - p[k].double()).abs().max()) for o, p in zip(x['out'], y['out']) for k in o}
z = d(a, b); print('old against new, not felt:', z); print('THE SAME' if max(z.values()) == 0 else 'NOT the old one'); print('new not felt against felt (must differ):', {k: round(v, 3) for k, v in d(b, c).items() if v})
