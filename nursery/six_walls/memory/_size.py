import os, sys; S='WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836'); os.chdir(S+'nursery'); sys.path[:0]=['fast9','.','gates','body','night/live']; sys.path.append('../na_check'); sys.argv=['x','-']
import gift, torch, plain_5 as J, kept_board
J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); z=kept_board.pack(J.fresh(1,1,opts=gift.OP),J); print({k:tuple(v.shape) for k,v in z.items()}, sum(v.numel() for v in z.values()))
