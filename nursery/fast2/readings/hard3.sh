# every line of the stricter gate 3 for one age of a run, any wiring.   bash tmp/hard3.sh TAG U SHEET "BIRTH:OPTS BIRTH:OPTS .." [LIVES]
#   -> trial/hard_TAG_uU.txt (slow judge plain_4: rights, wiped twins), hards_ (strict readings), hardl_ (led hand), hardd_ (room D at both hungers, F), harda_ (nobody holds the belly)
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; export PYTHONUTF8=1; TAG=$1; U=$2; SH=$3; N=${5:-8000}; L=""; O=""
for x in $4; do b=${x%:*}; o=${x#*:}; f=out/snap/${TAG}_ADGHKNPR_${b}_u$U.pt; L="$L $f:$o"; O="$O $o"; done
date > trial/hard_${TAG}_u$U.txt; echo "# $TAG u$U sheet $SH births $4" >> trial/hard_${TAG}_u$U.txt; : > trial/hards_${TAG}_u$U.txt
for o in $(echo $O | tr ' ' '\n' | sort -un); do F=""; for x in $L; do [ "${x##*:}" = "$o" ] && F="$F ${x%:*}"; done
  echo "## gifts $o" | tee -a trial/hard_${TAG}_u$U.txt >> trial/hards_${TAG}_u$U.txt
  python fast3/plain_4.py ADHKNPR $N $SH $o $F >> trial/hard_${TAG}_u$U.txt 2>&1; python fast3/plain_4.py G $((2 * N)) $SH $o $F >> trial/hard_${TAG}_u$U.txt 2>&1
  python fast3/strict.py $N $SH $o $F >> trial/hards_${TAG}_u$U.txt 2>&1; done
python fast3/led.py $N $SH $L > trial/hardl_${TAG}_u$U.txt 2>&1
python fast3/hungD.py $N $SH $L > trial/hardd_${TAG}_u$U.txt 2>&1
[ -f fast3/alone.py ] && python fast3/alone.py $N $SH $L > trial/harda_${TAG}_u$U.txt 2>&1
date >> trial/hard_${TAG}_u$U.txt
