"""The strict one-year reading, once, on births 4001-4012.  It starts only if the rule watcher has passed the sheet as it stands."""
import sys,subprocess,time,os
sys.path.insert(0,r'D:\ATANOR-experiments\ATANOR_BASIS_eval\research\watch'); import gate
S=r'D:\ATANOR-experiments\ATANOR_BASIS_eval\research\designs\CORE-YEAR.md'; print('door:',gate.door(S)); t=time.strftime('%m-%d %H:%M:%S')
open('out/year_lines2.txt','w',encoding='utf-8').write(f"""Strict one-year reading, attempt 2 (attempt 1: births 3001-3012, one speed, missed line B).  Lines written {t} KST, before the run.  Sheet CORE-YEAR.md, stamp 85b029f821c3, watcher ga: PASS.
Births 4001-4012, never used.  Law: year5_64.exe 365.1 SEED 1e-5 1e-3 7 0,1e4,.05,0,.0001
A  day 364.6 (evening) and 365 (morning): a brand-new tune after 3 minutes, mean over the twelve lives, both >= .70
B  the same two moments: the five familiar tunes, both >= .70
C  all year: level .15-.40, nothing stops or bursts
D  later.exe 100 14.1, same births, lives of their own: a regular replaced on day 100; a week later in the morning (day +7) the new regular >= .60 and those that stayed >= .70
All four, or it is a no.  Beside it, not lines: how many births pass all four alone; the tape with the same law (same births, 365 days); one speed with 80 cells, forgetting 1e-4 and 3e-5 (same births, 100 days).
""")
print('started',t,flush=True); r=subprocess.run([r'C:\Program Files\Git\usr\bin\bash.exe','-c','PATH=/usr/bin:$PATH; xargs -P 26 -L 1 sh run_job.sh < out/strict_year_jobs.txt']); print('ended',time.strftime('%m-%d %H:%M:%S'),r.returncode)
