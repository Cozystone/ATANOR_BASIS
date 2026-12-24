# every line of the stricter gate 3 for one age of a run.   bash tmp/hard.sh TAG OPTS "births" U SHEET
#   -> trial/hard_TAG_uU.txt (slow judge), hards_ (stricter readings), hardw_ (weighed reading of room G), hardl_ (room G with a led hand: LED6 LED8), hardd_ (room D at ordinary and double hunger, all three places, first meeting F)
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; TAG=$1; OPT=$2; B=$3; U=$4; SH=$5; F=""; W=""; LE=""; D=""; for b in $B; do F="$F out/snap/${TAG}_ADGHKNPR_${b}_u$U.pt"; W="$W,out/snap/${TAG}_ADGHKNPR_${b}_u$U.pt"; LE="$LE $b=snap/${TAG}_ADGHKNPR_${b}_u$U.pt"; D="$D out/snap/${TAG}_ADGHKNPR_${b}_u$U.pt:$OPT"; done
J=plain; [ $OPT -gt 7 ] && J=plain_2
(CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=8 PYTHONUTF8=1 python tmp/g3wf/room-G/s29_judge2.py files:$OPT:${W#,} 4096 $SH >> trial/hardw_${TAG}_u$U.txt 2>&1; cd tmp/g3wf/check-G; PYTHONUTF8=1 python c5_long.py 5000 $SH $LE >> ../../../trial/hardl_${TAG}_u$U.txt 2>&1) &
bash tmp/judge.sh $TAG $OPT "$B" $U $SH $J >> trial/hard_${TAG}_u$U.txt 2>&1
PYTHONUTF8=1 python fast/strict.py 8000 $SH $OPT $F >> trial/hards_${TAG}_u$U.txt 2>&1; PYTHONUTF8=1 python tmp/g3lead/hungD.py 8000 $SH $D >> trial/hardd_${TAG}_u$U.txt 2>&1; wait; date >> trial/hards_${TAG}_u$U.txt
