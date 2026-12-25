# tmp/hard4.sh for infants of a later nursery: the same readers, sheets and sizes, with that nursery's own net.   V=fast7 bash tmp/hardv.sh TAG U SHEET "BIRTH:GIFTS .." [LIVES]      results: trial/hardv_TAG_uU_SHEET/
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; export PYTHONUTF8=1; export V=${V:-fast7}; TAG=$1; U=$2; SH=$3; N=${5:-8000}; O=trial/hardv_${TAG}_u${U}_$SH; mkdir -p $O; L=""; G=""; BAD=""; ok() { [ $1 = 0 ] || BAD="$BAD $2"; }
for x in $4; do L="$L out/snap/${TAG}_ADGHKNPR_${x%:*}_u$U.pt:${x#*:}"; G="$G ${x#*:}"; done
echo "# $(date) $V $TAG u$U sheet $SH lives $N births $4" > $O/rooms.txt
(python tmp/g3sec_by_second_v.py $((N / 4)) $SH $L out=hardv_${TAG}_u${U}_$SH.json > $O/slow5.txt 2> $O/slow5.log && python tmp/g3sec/judge/table.py hardv_${TAG}_u${U}_$SH.json > $O/slow5_table.txt 2>&1) & W=$!
for g in $(echo $G | tr ' ' '\n' | sort -un); do F=""; for x in $L; do [ "${x##*:}" = "$g" ] && F="$F ${x%:*}"; done; echo "## gifts $g" >> $O/rooms.txt
  python $V/plain_5.py ADHKNPR $N $SH $g $F >> $O/rooms.txt 2>&1; ok $? rooms; python $V/plain_5.py G $((2 * N)) $SH $g $F >> $O/rooms.txt 2>&1; ok $? roomG; done; echo "# $(date) rooms done" >> $O/rooms.txt
python $V/lines.py $N $SH $O/lines.json $L > $O/lines.txt 2>&1; ok $? lines
python $V/paces.py $((N / 2)) $SH $L > $O/paces.txt 2>&1; ok $? paces
python $V/clockN.py $((N / 4)) $SH $L > $O/clock.txt 2>&1; ok $? clock
python $V/alone.py $N $SH $L > $O/alone.txt 2>&1; ok $? alone
wait $W; ok $? slow5; if [ -z "$BAD" ]; then echo "# $(date) all done" >> $O/rooms.txt; else echo "# $(date) NOT WHOLE, these ended badly:$BAD" >> $O/rooms.txt; fi
