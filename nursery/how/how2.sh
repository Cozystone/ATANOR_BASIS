# (lead, 12-30 10:18 by the clock)   how2: HOW IT IS GOT HERE, WITH TIME BETWEEN, AND A PARENT WHO LEADS THE HAND.
# After how1 (10:09): the home child's copy knew after one cover (.89) and had lost it after eight looks of other life (.10) ; three births of four had given up resting under a cover, so they never met the way that wants rest.
# Rooms: how_gap.py (na closed a hole at 10:16: a posture could have carried the way over an empty time).   Priced by hands without a brain, 2,000 lives, belly over the visit: by lot .23 ; the ways in a fixed order .51 ; a posture carried on .41 ; keeps what worked .64 ; told the way .73.
# Eight copies, births 4286 4283 4284 4285: 0-3 rooms with time between (㋘), 4-7 the same rooms, at one cover in four the parent leads the hand through the ways in an order drawn by lot (㋚).  40 pushes of 384 rooms.
# THE COUNT is na's (na_check/guided_paid.py): what worked against what did not, mean of just after the meal and just after the failure.   LINES, fixed now:
#   1  led copies, 15,360 rooms: .40 or more after four rounds, .20 or more above the same birth, and .20 or more just after a failure ; three births of four     -> the links can learn how it is got, whatever the birth
#   2  after 24 looks of other life (the hand led by lot, na's count for it) half of it or more is still there, in the same births                                       -> and it stays in the house
#   3  led less unled: .15 or more in the mean of the births                                                                                                                  -> the leading hand was what was missing ; else the time between did it, or nothing
#   4  childhood, made to pick: .010 or less lost in the mean, no room more than .10
# 1 and 2: the recipe goes to life's homes and into the days of ONE life.   1 without 2: longer visits, the way must be kept somewhere that lasts.   not 1: the hand gets quick numbers of its own (life's offer).
# I expect 1 6 in 10, 2 5 in 10, 3 7 in 10, 4 8 in 10.
cd "$NURSERY";  # (the working folder)
 . body/oldenv.sh; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 FOOD=1 GIFTDIR=pair_three MET=1 AWAKE=0 PAIRS=1 SHEETS=16 LETNUM=1.33,.23,.836 ROOMFILES=roomLot,roomTie,how_rooms,how_gap PYTHONPATH="../na_check" GB=${GB:-3.6} AT_ONCE=${AT_ONCE:-2} AX=18 LIVES=${LIVES:-384} EVERY=10 EXAM=515188 KEEP=${KEEP_:-2,5,10,20,40}
P=""; A=""; for k in ${DIETS:-㋘ ㋚}; do for b in ${BIRTHS:-4286 4283 4284 4285}; do P="$P,out/snap/one5_yIL892ADGHKNPRJm_${b}_u300.pt"; A="$A;$k/0/2e-5/turn*${X:-10}+news"; done; done; export ARMS="${A:1}"; P=${P:1}; N=${N:-how2}
python -B ../room.py 5 3.7 lead-$N || exit 1
echo "in $(date +%T)"; python -u -B night/calm/dose_led.py $N ${UPS:-40} ${DICE:-182} $P > night/calm/$N.txt 2>&1; echo "taught $? $(date +%T)"
python -B ../na_check/guided_paid.py 515186 500 night/live/$N/d${UPS:-40}.pt night/live/$N/d20.pt night/live/$N/d10.pt > night/calm/${N}_read.txt 2>&1; python -B night/calm/two_counts_any.py 515150 150 yIL892ADGHKNPRJm night/live/$N/d${UPS:-40}.pt > night/calm/${N}_old.txt 2>&1; echo "read $(date +%T)"
