# the second judgement of the stricter gate 3, chained: waits until the births in fast9/runs/gate3w.txt have grown up, then reads both ages exactly as the first were read (tmp/judge_all.sh), with that nursery's own net and two sheets that were never a main sheet; the clerk; room A alone once more; the side readings.   bash tmp/judge_second.sh
# a rehearsal: RUN=trial/x.txt TAG=na AGES="500:9001 600:9002" LIVES=800 J=trial/judge_try bash tmp/judge_second.sh
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; export PYTHONUTF8=1 V=fast9; RUN=${RUN:-fast9/runs/gate3w.txt}; TAG=${TAG:-g3w}; AGES=${AGES:-"7800:5525 8000:5526"}; LIVES=${LIVES:-8000}; J=${J:-trial/judge_g3w}; set -- $AGES; U1=${1%:*}; S1=${1#*:}; U2=${2%:*}; S2=${2#*:}; S=out/snap/${TAG}_ADGHKNPR; mkdir -p $J
B=$(grep "^$TAG " $RUN | sed -E "s/^$TAG ([0-9]+) .*gifts=([0-9]+).*/\1:\2/" | tr '\n' ' '); B=${B% }; NB=$(echo $B | wc -w)
if [ "$TAG" != g3w ]; then export CLERK_TEST_TAG=$TAG CLERK_TEST_RUN=$RUN CLERK_TEST_AGES="$U1:$S1,$U2:$S2" CLERK_TEST_LIVES=$LIVES; fi
say() { echo "$(date +%H:%M:%S) $*" >> $J/steps.txt; }
F() { for x in $B; do echo -n "${S}_${x%:*}_u$1.pt:${x#*:} "; done; }
grown() { for x in $B; do [ -f ${S}_${x%:*}_u$1.pt ] || return 1; done; return 0; }
say "births $B | run file $(md5sum < $RUN | cut -c1-32) | clerk $(md5sum < fast9/verdict_second.py | cut -c1-32)"
until grown $U2; do sleep 10; done; sleep 20; for u in $U1 $U2; do grown $u || say "u$u IS NOT WHOLE"; for x in $B; do say "u$u ${x%:*} $(md5sum < ${S}_${x%:*}_u$u.pt | cut -c1-32)"; done; done      # both ages are read after the rearing has ended: the card is free then
bash tmp/hardv.sh $TAG $U1 $S1 "$B" $LIVES > $J/hard_$U1.txt 2>&1 & P1=$!
until [ "$(grep -c '^JSON' trial/hardv_${TAG}_u${U1}_$S1/alone.txt 2>/dev/null)" = $NB ] || ! kill -0 $P1 2>/dev/null; do sleep 5; done; say "u$U1 read on the card"
bash tmp/hardv.sh $TAG $U2 $S2 "$B" $LIVES > $J/hard_$U2.txt 2>&1; wait $P1; say "both ages read"
if python fast9/verdict_second.py trial/hardv_${TAG}_u${U1}_$S1 trial/hardv_${TAG}_u${U2}_$S2 > $J/verdict.txt 2>&1; then say "verdict written"; else say "NO VERDICT: $(tail -n 1 $J/verdict.txt | cut -c1-300)"; fi
ROOMS=A python fast9/alone.py $((3 * LIVES)) $((S1 + 2)) $(F $U1) > $J/A_alone_${U1}.txt 2>&1; ROOMS=A python fast9/alone.py $((3 * LIVES)) $((S2 + 2)) $(F $U2) > $J/A_alone_${U2}.txt 2>&1; say "room A alone read again"
set -- $(F $U2); q=0; while [ $# -gt 0 ]; do SCORES_DUE=1 CUDA_VISIBLE_DEVICES=-1 THREADS=6 OMP_NUM_THREADS=6 python fast9/doubt/extra.py $((LIVES / 2)) $S2 ${@:1:4} > $J/extra_$q.txt 2>&1 & q=$((q + 1)); shift $(( $# < 4 ? $# : 4 )); done; wait; say "side readings done"
