"""use_home.py = na_check/walk_homes.py (na's ruler: law kept against law dealt anew at every glass) to the letter, but with the houses as they are built now (a glass that is heard when it comes off, c1) and HARM.  Same arguments."""
import os, sys; S_ = 'WORK/'; src = open(S_ + 'na_check/walk_homes.py', encoding='utf-8').read()
def put(a, b):
    global src; assert src.count(a) >= 1, a; src = src.replace(a, b)
put("S_ + 'na_check/exam_rooms', ", ""); put("w.floor, w.harm, w.room, w.wide = .2, 1.,", "w.floor, w.harm, w.room, w.wide = .2, float(os.environ.get('HARM', 1)),"); put("x.rstrip('n').split('#')", "(x[:-1] if x.endswith('n') and not x.endswith('homen') else x).split('#')"); exec(compile(src, 'walk_homes.py', 'exec'))
