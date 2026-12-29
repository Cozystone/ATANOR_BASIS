#!/bin/bash
# One reading on births never looked at while choosing: 5001..5024.  Lines are in read_ring.py and in CORE-RING.md, written before.
cd /d/ATANOR-experiments/world-first/core/gear; [ -f strict.log ] && { echo "already read once"; exit 1; }
{ echo "started $(date '+%Y-%m-%d %H:%M:%S') Korea"; sha256sum ring.h ../loop5.h ring2.c illness.c ringyear.c read_ring.py ring2.exe ring2_tape.exe illness.exe illness_tape.exe ringyear.exe; } > strict.log
S="$(seq 5001 5024)"
for x in ring2 ring2_tape illness illness_tape; do echo "$S" | xargs -P 24 -I{} ./$x.exe {} | sort > st_$x.txt; done
for m in 1 0 3; do echo "$S" | xargs -P 24 -I{} ./ringyear.exe 100.1 {} $m | sort > st_year$m.txt; echo "mode $m done $(date '+%H:%M:%S')" >> strict.log; done
echo "ended $(date '+%Y-%m-%d %H:%M:%S') Korea" >> strict.log; touch strict.done
