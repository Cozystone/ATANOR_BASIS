# the second judgement of the stricter gate 3, chained: waits for the two ages of the births in fast9/runs/gate3w.txt and reads them exactly as the first was read (tmp/judge_all.sh), with that nursery's own net and two unused sheets.   bash tmp/judge_second.sh
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; export PYTHONUTF8=1 V=fast9; S=out/snap/g3w_ADGHKNPR; J=trial/judge_g3w; mkdir -p $J; B=$(grep "^g3w " fast9/runs/gate3w.txt | sed -E 's/^g3w ([0-9]+) .*gifts=([0-9]+).*/\1:\2/' | tr '\n' ' '); B=${B% }; LAST=${B##* }; LAST=${LAST%:*}; NB=$(echo $B | wc -w)
say() { echo "$(date +%H:%M:%S) $*" >> $J/steps.txt; }
F() { for x in $B; do echo -n "${S}_${x%:*}_u$1.pt:${x#*:} "; done; }
say "births $B"
until [ -f ${S}_${LAST}_u7800.pt ]; do sleep 10; done; sleep 15; say "u7800 is there"; bash tmp/hardv.sh g3w 7800 5525 "$B" 8000 > $J/hard_7800.txt 2>&1 & P1=$!
until [ -f ${S}_${LAST}_u8000.pt ]; do sleep 10; done; sleep 15; say "u8000 is there"
until [ "$(grep -c '^JSON' trial/hardv_g3w_u7800_5525/alone.txt 2>/dev/null)" = $NB ] || ! kill -0 $P1 2>/dev/null; do sleep 5; done; say "u7800 read on the card"
bash tmp/hardv.sh g3w 8000 5526 "$B" 8000 > $J/hard_8000.txt 2>&1; wait $P1; say "both ages read"
for d in hardv_g3w_u7800_5525 hardv_g3w_u8000_5526; do echo "## $d"; python fast4/bell.py trial/$d; done > $J/bell.txt 2>&1
python fast9/verdict_second.py trial/hardv_g3w_u7800_5525 trial/hardv_g3w_u8000_5526 > $J/verdict.txt 2>&1; say "verdict written"
ROOMS=A python fast9/alone.py 24000 5527 $(F 7800) > $J/A_alone_7800_5527.txt 2>&1; ROOMS=A python fast9/alone.py 24000 5528 $(F 8000) > $J/A_alone_8000_5528.txt 2>&1; say "room A alone read again"
