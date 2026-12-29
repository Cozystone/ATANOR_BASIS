# (06:15) one4.sh with the measuring of childhood's axes cut to what one1 had (1,152 lives a brain ; memory said: with four brains it took 13 minutes and the rehearsal would have been cut off).  Nothing lived before.  Lines as in one4.sh:
# (lead, 12-30 06:08, written before it starts)  A second name under memory's joined copy (one1: board of pairs + day by the turned rule + ga's night in one uncut life, all five lines passed, one brain, one set of dice).
# Asked to break it: FOUR births instead of one (4283 4284 4285 4286, each its own axes), other dice (132), other exam rooms (515120), memory's program as it stands now (links that childhood never pushed learn from the first day: the form that is carried on).
# Twelve copies: for every birth two with everything and one without the night.  Four short days of 16,384 looks, one new kind a day (w r p k), a quarter at home, no old room ; what hurts at home changes after the second evening.
# Lines (memory's own, taken over birth by birth):
#   1 childhood: every one of the twelve within .01 of its own day 0 on the mean, no room lost by more than .06
#   2 new kinds: all four above their own day 0 in every copy, by .03 or more
#   3 home, emptied memory, after the 2nd night: of the touches on what hurts at most .10 in at least 7 of 8 with the night ; the four without between .20 and .47
#   4 after the change, two nights later: at most .10 in at least 6 of 8
#   It has two names if all four hold.  If a birth falls out as a whole, it is said by name.
# Beside every share: how often it rests there (a share of few touches says little), as memory prints it.
# I expect: 1 yes (8 in 10), 2 yes (7 in 10), 3 yes (6 in 10), 4 (5 in 10).  4283 and 4284 have weaker names and calls.
cd "WORK/nursery"; . body/oldenv.sh; export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 FOOD=1 GIFTDIR=pair_learn PAIRS=1 SHEETS=16 ROOMFILES=roomLot,roomTie GB=${GB:-4} THREADS=4 AT_ONCE=5 HOME_=.25
P=out/snap/one5_yIL892ADGHKNPRJm; ALL=${P}_4283_u300.pt,${P}_4284_u300.pt,${P}_4285_u300.pt,${P}_4286_u300.pt
A='wrpk/0/2e-5/turn*5+grow+night'; B='wrpk/0/2e-5/turn*5+grow'; T="$A;$A;$B"; export ARMS="$T;$T;$T;$T"
python -B ../room.py 7.5 4 lead-one4b || exit 1
echo "1. a rehearsal, two days of nine minutes $(date +%T)"; AX=2 PART=512 PER=1 EVEN=1 EVE=1 SEE= SHIFT=1 EXAMN=16 EXAM=515121 timeout 900 python -B night/live/flock_life.py one4try 2 132 $ALL > night/calm/one4try.txt 2>&1 || { echo 'THE REHEARSAL FELL'; tail -5 night/calm/one4try.txt; exit 1; }
echo "2. the life $(date +%T)"; AX=18 PART=2048 PER=8 EVEN=8 EVE=8 SEE= SHIFT=2 EXAMN=400 EXAM=515120 timeout 7200 python -B night/live/flock_life.py one4 32 132 $ALL > night/calm/one4.txt 2>&1; echo "ended $? $(date +%T)"
