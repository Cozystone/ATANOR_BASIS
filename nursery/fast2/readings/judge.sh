# the judged exams of an attempt.   bash tmp/judge.sh TAG OPTS "births" U SHEET   -> trial/judge_TAG_uU.txt   (the slow judge plain.py; 4000 lives a room, 16000 for room G)
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; TAG=$1; OPT=$2; B=$3; U=$4; SH=$5; J=${6:-plain}; F=""; for b in $B; do F="$F out/snap/${TAG}_ADGHKNPR_${b}_u$U.pt"; done
date; echo "# $TAG u$U sheet $SH births $B"; PYTHONUTF8=1 python fast/$J.py ADHKNPR 4000 $SH $OPT $F; PYTHONUTF8=1 python fast/$J.py G 16000 $SH $OPT $F; date
