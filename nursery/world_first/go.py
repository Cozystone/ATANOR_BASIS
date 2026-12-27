"""python go.py MODULE ARGS..    a light door: helper processes load only this, not the brain library (it cost 1.6 GB for each of 32 on 12-27)"""
if __name__=='__main__': import os; os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'); import sys, importlib; sys.argv=sys.argv[1:]; importlib.import_module(sys.argv[0]).main()
