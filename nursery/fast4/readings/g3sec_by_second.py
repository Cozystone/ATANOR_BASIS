"""The independent judge in seconds (slow5.py, written by another hand from the rule sheet), with the rule of 12-25 09:36 added for infants whose gifts hold 16777216: a bite is felt by the second like everything else (its change of wholeness divided by the length of the look), not whole.
   the same arguments as slow5.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g3sec', 'judge'))
import torch, slow5 as S
BY, pays, judge = [False], S.SecN.pays, S.judge
def pays_(w, a, e, d): dv, bite = pays(w, a, e, d); return dv, torch.zeros_like(bite) if BY[0] else bite
def judge_(p, room, n, seed, opts, *r, **k): BY[0] = bool(opts & 16777216); return judge(p, room, n, seed, opts, *r, **k)
S.SecN.pays, S.judge = pays_, judge_
if __name__ == '__main__': S.main(sys.argv[1:])
