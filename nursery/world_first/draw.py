"""python draw.py SEED N    fresh moments in the worlds never lived"""
if __name__=='__main__':
    import os; os.environ.update(OPENBLAS_NUM_THREADS='1'); import sys,pickle,bodies; from worlds import KEPT; X=bodies.moments(KEPT,int(sys.argv[1]),int(sys.argv[2]),procs=6); pickle.dump(X,open(f'D:/ATANOR-experiments/world-first/out/fresh_{sys.argv[1]}.pkl','wb')); print(len(X),'moments drawn')
