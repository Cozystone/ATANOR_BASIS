"""seat maker, 12-30: write down once what the eye and the ear make of all films and sayings, so that long runs need not hold the pictures (2 GB) in memory.
python keep_codes.py EYE EAR   -> eye/codes_{l2_,e2_}EYE.npz , ear/codes_EAR.npz"""
import sys, os; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE, HERE + '../eye']; sys.argv = ['x', '-']
import torch, numpy as np, eye as Ey, hear as He
torch.set_grad_enabled(False)
for tag in ('l2_', 'e2_'): z, l = Ey.codes(tag, ARG[0]); np.savez(HERE + f'../eye/codes_{tag}{ARG[0]}.npz', z=z.cpu().half().numpy(), l=l.cpu().numpy()); print(tag, tuple(z.shape))
z = He.codes(ARG[1]); _, _, W, WHO, ex, quiet, names, exw = He.sounds(); np.savez(HERE + f'codes_{ARG[1]}.npz', z=z.cpu().numpy(), word=W.numpy(), who=WHO.numpy(), ex=ex.numpy(), quiet=quiet.numpy(), names=names, exw=exw); print('sayings', tuple(z.shape))
