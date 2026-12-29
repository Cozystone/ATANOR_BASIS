"""run any program of the nursery with the files of a gift folder in the place of plain_5 / engine / anyroom, its text untouched (seat na, 12-30).   GIFTDIR=pair_gift PAIRS=1 SHEETS=16 python ../na_check/with.py gates/one46.py ..the program's own words..      (OP of the new trust: -245625080)"""
import sys, os, runpy; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; import gift
if float(os.environ.get('GBMEM', 3)) and not os.environ.get('CPU'):
    import torch; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GBMEM', 3)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
