"""(12-30 07:22, seat 기억) join_life2.py: another walker (WALKER=join_flock3.py: every look is the child's own function, a home that can hear), homes as the kind that is lived in (KINDS = the home's letter ; NOEXAM: letters no exam is made of), ..@deaf."""
F = 'WORK/nursery/night/live/join_life2.py'; t = open(F, encoding='utf-8').read(); open('WORK/memory_seat/join_life2_before_hearth.py', 'w', encoding='utf-8').write(t)
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:90]); t = t.replace(a, b)
put("for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)\n", "sys.path.append('../life_home/rooms')\nfor x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)\n")
put("NEW = sorted(set(''.join(KINDS)) - {'-'});", "NEW = sorted(set(''.join(KINDS)) - {'-'} - set(os.environ.get('NOEXAM', '')));")
put("os.environ.update(KEEP='1' if", "os.environ.update(DEAFS=','.join('1' if '@deaf' in r else '0' for r in RULE), SAY_HOME=os.environ.get('SAY_HOME', f'night/live/{TAG}_home.txt'), KEEP='1' if")
put("'night/live/join_flock2.py'", "'night/live/' + os.environ.get('WALKER', 'join_flock2.py')")
put('''  ..@still     the core's own links''', '''  WALKER=join_flock3.py   (12-30 07:22) every look is one_child.Being.look, the function by which the child itself lives (seat of life), with speech's ear and mouth in a home that can hear ; KINDS may be a home's letter then (NOEXAM: no exam is made of it) ; ..@deaf  hears nothing at home
  ..@still     the core's own links''')
open(F, 'w', encoding='utf-8').write(t); compile(t, 'join_life2', 'exec'); print('mended', len(t))
