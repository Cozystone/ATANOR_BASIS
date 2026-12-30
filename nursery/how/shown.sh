# (lead, 12-30 12:55)   shown: THE PARENT HOLDS HER HAND AND TRIES THIS AND THAT, THEN LETS GO.   From birth.   Dice 186, sheet 515201.
# House ㋝ (how_shown.py): cover 1 led through all three ways by lot until it opens ; covers 2, 4 .. led one act by lot, then it goes ; covers 3, 5 .. her own hand.  Only her own covers teach (dose_own.py, letter o).  In led looks 'I did this' is not written (ga).  The parent does not know the way.  No new part, nothing new inborn.
# One life in four in the sixteen rooms of childhood (MIX).
# Copies 0-3: that house (4286 4283 4284 4285).   Copies 4-7: the twin ㋞, the same births, dice, hand and meals, but the way is drawn anew each time a cover of her own begins, so what was shown says nothing.
# Judged once, at the fortieth push, by na's ruler with nobody leading ; the gap lived by her own hand beside it ; childhood by old_side.py beside.   The sixteenth school thrown.   If it stands: again from birth with new dice before a name.
cd "$WORK/nursery"; . body/oldenv.sh; unset FOOD GIFTDIR MET AWAKE PAIRS SHEETS LETNUM; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 ROOMFILES=roomLot,roomTie,how_rooms,how_gap,how_busy,how_shown PYTHONPATH="../na_check" GB=${GB:-3.6} AT_ONCE=${AT_ONCE:-2} AX=${AX:-6} LIVES=${LIVES:-512} MIX=${MIX:-128} EVERY=10 EXAM=515201 KEEP=${KEEP_:-5,10,20,30,40} CUTS=${CUTS:-oooooooo}
N=${N:-shown}; P=""; A=""; for k in ㋝ ㋞; do for b in 4286 4283 4284 4285; do P="$P,out/snap/one5_yIL892ADGHKNPRJm_${b}_u300.pt"; A="$A;$k/0/2e-5/turn*10+news"; done; done; export ARMS="${A:1}"; P=${P:1}
FIRST=${FIRST:-1} python -B ../room.py 5 3.7 lead-$N || exit 1
echo "in $(date +%T)"; python -u -B night/calm/dose_own.py $N ${UPS:-40} ${DICE:-186} $P > night/calm/$N.txt 2>&1; echo "taught $? $(date +%T)"
