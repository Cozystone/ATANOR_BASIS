"""runs song.exe over births, prints means"""
import sys, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from go import HERE, OUT, births, parse, mean
name, bb, prog, hours, *keys = sys.argv[1:]
f = os.path.join(OUT, name + '.txt'); k = 1
while os.path.exists(f): k += 1; f = os.path.join(OUT, '%s__%d.txt' % (name, k))
with ThreadPoolExecutor(10) as ex: L = list(ex.map(lambda s: subprocess.run([os.path.join(HERE, prog + '.exe'), hours, str(s), *keys], capture_output=True, text=True, timeout=600).stdout, births(bb)))
open(f, 'w', newline='\n').writelines(L); R = parse(L)
print(name, len(R), 'births,', hours, 'h', *keys)
for w in ('size', 'hard', 'onelimb'): print('   %-8s' % w, ' '.join('%7.2f' % mean(R, w + str(i)) for i in range(1, 9)))
print('   miss first and last eighth %.3f %.3f' % (mean(R, 'miss1'), mean(R, 'miss8')))
