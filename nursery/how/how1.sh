# (lead, 12-30 09:41 by the clock, before anything of it is seen, the price of the room (how0) included)   CAN HER LINKS LEARN "THIS IS HOW IT GOES HERE" AT ALL, AND FROM HOW MANY ROOMS?
# Four births, each taught by 384 lives at once in rooms where the way to open the cover is drawn by lot (letter of all three ways), 40 pushes = 15,360 rooms, childhood held back (turn*10), read after 768, 1,920, 3,840, 7,680 and 15,360 rooms.  Nobody is brought up so ; it is a ceiling, as far.py and dose.py were.
# RULER: the first act at a new cover, covers 5 to 12, every way weighed alike.  Any habit, any fixed order: 1/3.
# LINES  1 .53 or more (1/3 + .20) after 15,360 rooms in three births of four: the links can learn it, no new organ is needed, the test of moving house has its subject
#        2 the first reading at .40 or more in three of four: so many rooms does it take ; the days of one life are set beside it (768 rooms in four short days)
#        3 childhood, had she to pick, within .010 in the mean, no room more than .10 lost
#        4 under .40 after 15,360: these links cannot learn it in this way ; then the hand's quick numbers (life's) come to the table
# I expect: 1 6 in 10 ; 2 at 3,840 rooms ; 3 7 in 10 ; 4 2 in 10.
cd "$NURSERY";  # (the working folder)
 . body/oldenv.sh; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 FOOD=1 GIFTDIR=pair_three MET=1 AWAKE=0 PAIRS=1 SHEETS=16 LETNUM=1.33,.23,.836 ROOMFILES=roomLot,roomTie,how_rooms PYTHONPATH="../na_check" GB=${GB:-3.0} AT_ONCE=${AT_ONCE:-2} AX=18 LIVES=${LIVES:-384} EVERY=10 EXAM=515172 KEEP=${KEEP_:-2,5,10,20,40}
P=""; A=""; for b in ${BIRTHS:-4286 4283 4284 4285}; do P="$P,out/snap/one5_yIL892ADGHKNPRJm_${b}_u300.pt"; for k in ${DIETS:-㋐}; do A="$A;$k/0/2e-5/turn*${X:-10}+news"; done; done; export ARMS="${A:1}"; P=${P:1}; N=${N:-how1}
python -B ../room.py 5 3.1 lead-$N || exit 1
echo "in $(date +%T)"; python -u -B night/calm/dose.py $N ${UPS:-40} ${DICE:-180} $P > night/calm/$N.txt 2>&1; echo "taught $? $(date +%T)"
F=""; for d in ${KEEP//,/ }; do F="$F night/live/$N/d$d.pt"; done
python -B night/calm/how_read.py 515184 1000 ${ASK:-㋐} $F > night/calm/${N}_read.txt 2>&1; ROOMFILES=roomLot,roomTie python -B night/calm/two_counts_any.py 515150 150 yIL892ADGHKNPRJm ${P//,/ } night/live/$N/d40.pt > night/calm/${N}_old.txt 2>&1; echo "read $(date +%T)"
