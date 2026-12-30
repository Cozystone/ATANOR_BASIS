# (lead, 12-30 10:18 by the clock, mended 10:45)   how2: HOW IT IS GOT HERE, WITH TIME BETWEEN, AND A PARENT WHO LEADS THE HAND.
# After how1 (10:09): the home child's copy knew after two covers (na's ruler: .95) and had lost it after nine looks ; three births of four had given up resting under a cover, so they never met the way that wants rest.
# Rooms: how_gap.py.  First started 10:24, stopped 10:32 after five pushes, nothing read from it: the room whispered at the look that matters (voice.py, life's way of measuring: +129 ; no voice at all for resting in two births).
# Now: one right act opens ; 0 to 30 looks between the covers, short ones more often, small bites meanwhile ; hunger .6.
# Eight copies, births 4286 4283 4284 4285: 0-3 rooms with time between (㋘), 4-7 the same rooms, at one cover in four the parent leads the hand through the ways in an order drawn by lot (㋚).  40 pushes of 384 rooms.
# THE LINES are in how_lines.txt (na's, 10:19), and na reads first (how2_judge.py 79e4c8da0d99368a, guided_paid.py 50a56c451557c479, sheet 515188).   childhood, made to pick: .010 or less lost in the mean, no room more than .10
# I expect: hands it on 7 in 10, keeps it over 24 looks 5 in 10, led better than unled 5 in 10, childhood 7 in 10.
cd "$NURSERY"; . body/oldenv.sh; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 FOOD=1 GIFTDIR=pair_three MET=1 AWAKE=0 PAIRS=1 SHEETS=16 LETNUM=1.33,.23,.836 ROOMFILES=roomLot,roomTie,how_rooms,how_gap PYTHONPATH="../na_check" GB=${GB:-3.6} AT_ONCE=${AT_ONCE:-2} AX=18 LIVES=${LIVES:-384} EVERY=10 EXAM=515188 KEEP=${KEEP_:-2,5,10,20,40}
P=""; A=""; for k in ${DIETS:-㋘ ㋚}; do for b in ${BIRTHS:-4286 4283 4284 4285}; do P="$P,out/snap/one5_yIL892ADGHKNPRJm_${b}_u300.pt"; A="$A;$k/0/2e-5/turn*${X:-10}+news"; done; done; export ARMS="${A:1}"; P=${P:1}; N=${N:-how2}
python -B ../room.py 5 3.7 lead-$N || exit 1
echo "in $(date +%T)"; python -u -B night/calm/dose_led.py $N ${UPS:-40} ${DICE:-182} $P > night/calm/$N.txt 2>&1; echo "taught $? $(date +%T)"
python -B night/calm/two_counts_any.py 515150 150 yIL892ADGHKNPRJm night/live/$N/d${UPS:-40}.pt > night/calm/${N}_old.txt 2>&1; echo "read $(date +%T)"
