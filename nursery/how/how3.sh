# (lead, 12-30 11:31)   how3: THE SAME LESSON WITH LESS.   The founder, 11:22: is it right to call parts the way of emergence, how many are there, is there a limit?
# Nothing is added. The lesson is how2 to the letter (dice 182, rooms ㋘, 40 pushes of 384 rooms, turn*10+news), births 4286 4283 4284 4285 twice:
#   copies 0-3  without the two old sheets (S12)       copies 4-7  without the sixteen joined sheets (BANK) ; what is silent stays silent while the rest learns
# WHY: na found the way of opening written in the sixteen sheets for 24 looks and more, and the hand asking only the two old sheets, which fade at once: near at hand lies an easy answer.  Life found a taught brain that keeps it in the joined links after all, and does as well with the bank emptied.
# THE LINES, written before (na's two, unchanged): hands it on: the smaller of the two moments after four rounds >= .40 and >= .20 above the same birth, three births of four ; keeps it: hand led by lot, after 24 looks >= .20 and >= half of what it is at once, three of four.
# Beside them: d40 of how2, copies 0-3 (all three memories), same births, same dice.
# WHAT IT CAN SAY: 'this lesson can (cannot) be learnt without X by a brain that grew up with X'.  Not: 'X is not needed' ; that says only a twin reared without it (na, ga).
# I expect: S12 hands on 5 in 10, keeps 3 in 10 ; BANK hands on 8 in 10, keeps 2 in 10.  Childhood falls at the cut in both (S12 more).
cd "$NURSERY"; . body/oldenv.sh; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 FOOD=1 GIFTDIR=pair_three MET=1 AWAKE=0 PAIRS=1 SHEETS=16 LETNUM=1.33,.23,.836 ROOMFILES=roomLot,roomTie,how_rooms,how_gap PYTHONPATH="../na_check" GB=${GB:-3.6} AT_ONCE=${AT_ONCE:-2} AX=18 LIVES=${LIVES:-384} EVERY=10 EXAM=515188 KEEP=${KEEP_:-5,10,20,40}
N=${N:-how3}; P=""; A=""; for c in S12 BANK; do for b in ${BIRTHS:-4286 4283 4284 4285}; do P="$P,out/less/${c}_$b.pt"; A="$A;㋘/0/2e-5/turn*10+news"; done; done; export ARMS="${A:1}"; P=${P:1}
CUDA_VISIBLE_DEVICES=-1 python -B night/calm/less.py || exit 1
python -B ../room.py 5 3.7 lead-$N || exit 1
echo "in $(date +%T)"; python -u -B night/calm/dose_less.py $N ${UPS:-40} ${DICE:-182} $P > night/calm/$N.txt 2>&1; echo "taught $? $(date +%T)"
python -B night/calm/two_counts_any.py 515150 150 yIL892ADGHKNPRJm night/live/$N/d0.pt night/live/$N/d${UPS:-40}.pt > night/calm/${N}_old.txt 2>&1; echo "read $(date +%T)"
