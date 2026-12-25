"""g3sec_by_second.py for infants of a later nursery: the same independent judge, with that nursery's own net (V=fast7 in the environment); the exam files of the rooms are the same.  The same arguments as slow5.py"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); NUR = os.path.dirname(HERE); V = os.environ['V']
sys.path[:0] = [NUR, os.path.join(NUR, V)]
import plain_5
assert os.path.basename(os.path.dirname(os.path.abspath(plain_5.__file__))) == V
sys.path.insert(0, HERE)
import g3sec_by_second as B      # imports slow5, which finds plain_5 already loaded
assert B.S.Pl is plain_5
if __name__ == '__main__': B.S.main(sys.argv[1:])
