# the old gates that move most (3, 4 and 6, 12, 10), on the same practice sheets as the untaught brains.  bash short.sh NAME PATTERN
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; . body/oldenv.sh; export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 NET=fast9; O=/d/claude-tmp/claude/s/395610002517/scratchpad/resit; G=1901858568; SH=99401
F=""; for s in 4283 4284 4285 4286; do F="$F $(echo $2 | sed s/SEED/$s/)"; done
{ date '+%T'; echo "# 3"; python gates/one3.py 2000 $SH $G $F; date '+%T'; echo "# 4 6"; python gates/one46.py 1000 $SH $G $F; date '+%T'; echo "# 12"; python gates/gate12.py 1000 $SH $G $F; date '+%T'; echo "# 9 10"; python gates/gate910b.py 1000 $SH $G $F; date '+%T'; echo ALLDONE; } > $O/$1.txt 2>&1
