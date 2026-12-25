# every line of the stricter gate 3 for one age of a run whose infants live in seconds.   bash tmp/hard4.sh TAG U SHEET "BIRTH:GIFTS BIRTH:GIFTS .." [LIVES]
#   trial/hard4_TAG_uU_SHEET/  rooms.txt  slow judge plain_5: rights, wiped twins (silent and swapped words in H), one look a second
#                              lines.txt  the strict readings (lines.py), alone.txt  nobody holds the belly (slow judge), paces.txt  1, 2, 4 looks a second and uneven, clock.txt  the timing ruler of room N, slow5.txt  the independent judge in seconds
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; export PYTHONUTF8=1; TAG=$1; U=$2; SH=$3; N=${5:-8000}; O=trial/hard4_${TAG}_u${U}_$SH; mkdir -p $O; L=""; G=""
for x in $4; do L="$L out/snap/${TAG}_ADGHKNPR_${x%:*}_u$U.pt:${x#*:}"; G="$G ${x#*:}"; done
echo "# $(date) $TAG u$U sheet $SH lives $N births $4" > $O/rooms.txt
(python tmp/g3sec_by_second.py $((N / 4)) $SH $L out=hard4_${TAG}_u${U}_$SH.json > $O/slow5.txt 2> $O/slow5.log; python tmp/g3sec/judge/table.py hard4_${TAG}_u${U}_$SH.json > $O/slow5_table.txt 2>&1) &      # the independent judge, on the processor, beside the rest
for g in $(echo $G | tr ' ' '\n' | sort -un); do F=""; for x in $L; do [ "${x##*:}" = "$g" ] && F="$F ${x%:*}"; done; echo "## gifts $g" >> $O/rooms.txt
  python fast4/plain_5.py ADHKNPR $N $SH $g $F >> $O/rooms.txt 2>&1; python fast4/plain_5.py G $((2 * N)) $SH $g $F >> $O/rooms.txt 2>&1; done; echo "# $(date) rooms done" >> $O/rooms.txt
python fast4/lines.py $N $SH $O/lines.json $L > $O/lines.txt 2>&1
python fast4/paces.py $((N / 2)) $SH $L > $O/paces.txt 2>&1
python fast4/clockN.py $((N / 4)) $SH $L > $O/clock.txt 2>&1
python fast4/alone.py $N $SH $L > $O/alone.txt 2>&1
wait; echo "# $(date) all done" >> $O/rooms.txt
