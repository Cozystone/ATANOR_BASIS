#!/bin/bash
# One reading on births never looked at while choosing: 5001..5024.  The lines are in read_ringc.py and in CORE-RINGC.md, written before.
cd /d/ATANOR-experiments/world-first/core/latch; [ -f strict.log ] && { echo "already read once"; exit 1; }
{ echo "started $(date '+%Y-%m-%d %H:%M:%S') Korea"; sha256sum ../gear/ringc.h ../loop5.h ../howl/howl.h ../gear/ring.h ../howl/prove.c ../gear/ring2.c ../gear/illness.c ../gear/ringyear.c ../gear/room.c ../howl/rest.c ../howl/wall.c bang.c loud.c read_ringc.py final/*.exe; } > strict.log
S="${1:-$(seq 5001 5024)}"; H="${2:-$(seq 5001 5012)}"; DAYS=${3:-100.1}; mkdir -p one
for x in prove prove_tape ring2 ring2_tape ill ill_tape rest wall wall_tape bang loud howl_ill howl_rest howl_bang howl_ring2; do echo "$S" | xargs -P 30 -I{} ./final/$x.exe {} | sort > st_$x.txt; done
echo "$S" | xargs -P 30 -I{} ./final/room.exe 2 {} 0 1 .6 | sort > st_room.txt; echo "$S" | xargs -P 30 -I{} ./final/room.exe 2 {} 1 1 .6 | sort > st_room_held.txt; echo "$S" | xargs -P 30 -I{} ./final/room.exe 2 {} 0 0 .6 | sort > st_room_off.txt; echo "$S" | xargs -P 30 -I{} ./final/room_tape.exe 2 {} 0 1 .6 | sort > st_room_tape.txt
echo "first hours done $(date '+%H:%M:%S')" >> strict.log
{ echo "$S" | sed 's/^/y1 /'; echo "$H" | sed 's/^/old /'; echo "$H" | sed 's/^/tape /'; echo "$H" | sed 's/^/tied /'; echo "$H" | sed 's/^/first /'; echo "$H" | sed 's/^/howl /'; } | xargs -P 32 -L1 sh -c 'case $0 in y1) ./final/year.exe '$DAYS' $1 1;; tape) ./final/year_tape.exe '$DAYS' $1 1;; tied) ./final/year.exe '$DAYS' $1 4;; old) ./final/old_year.exe '$DAYS' $1 0;; first) ./final/old_year.exe '$DAYS' $1 3;; howl) ./final/howl_year.exe '$DAYS' $1 1;; esac > one/$0_$1.txt'
for k in y1 tape tied old first howl; do cat one/${k}_*.txt | grep -v '^cuts' > st_$k.txt; done; cat one/y1_*.txt | grep '^cuts' > st_cuts.txt
echo "ended $(date '+%Y-%m-%d %H:%M:%S') Korea" >> strict.log; touch strict.done
