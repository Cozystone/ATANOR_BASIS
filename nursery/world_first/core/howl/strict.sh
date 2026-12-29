#!/bin/bash
# One reading on births never looked at while choosing: 5001..5024.  The lines are in read_howl.py and in CORE-HOWL.md, written before.
cd /d/ATANOR-experiments/world-first/core/howl; [ -f strict.log ] && { echo "already read once"; exit 1; }
{ echo "started $(date '+%Y-%m-%d %H:%M:%S') Korea"; sha256sum howl.h ../loop5.h prove.c ../gear/ring2.c ../gear/illness.c ../gear/ringyear.c ../gear/room.c rest.c read_howl.py prove.exe prove_tape.exe ring2.exe ring2_tape.exe illness.exe illness_tape.exe ringyear.exe ringyear_tape.exe room.exe room_tape.exe rest.exe wall.c wall.exe wall_tape.exe ../gear/ringyear.exe; } > strict.log
S="$(seq 5001 5024)"; H="$(seq 5001 5012)"
for x in prove prove_tape ring2 ring2_tape illness illness_tape rest wall wall_tape; do echo "$S" | xargs -P 24 -I{} ./$x.exe {} | sort > st_${x/illness/ill}.txt; done
# beside, no lines: the room of musical boxes, two hours (free, hand held, learning cut, tape)
echo "$S" | xargs -P 24 -I{} ./room.exe 2 {} 0 1 .6 | sort > st_room.txt; echo "$S" | xargs -P 24 -I{} ./room.exe 2 {} 1 1 .6 | sort > st_room_held.txt; echo "$S" | xargs -P 24 -I{} ./room.exe 2 {} 0 0 .6 | sort > st_room_off.txt; echo "$S" | xargs -P 24 -I{} ./room_tape.exe 2 {} 0 1 .6 | sort > st_room_tape.txt
echo "first hours done $(date '+%H:%M:%S')" >> strict.log
{ echo "$S" | sed 's/^/y1 /'; echo "$H" | sed 's/^/tape /'; echo "$H" | sed 's/^/tied /'; echo "$H" | sed 's/^/first /'; echo "$H" | sed 's/^/old /'; } | xargs -P 30 -L1 sh -c 'case $0 in y1) ./ringyear.exe 100.1 $1 1 > st_one_y1_$1.txt;; tape) ./ringyear_tape.exe 100.1 $1 1 > st_one_tape_$1.txt;; tied) ./ringyear.exe 100.1 $1 4 > st_one_tied_$1.txt;; first) ../gear/ringyear.exe 100.1 $1 3 > st_one_first_$1.txt;; old) ../gear/ringyear.exe 100.1 $1 0 > st_one_old_$1.txt;; esac'
for k in y1 tape tied first old; do cat st_one_${k}_50*.txt | grep -v '^cuts' > st_$k.txt; done; cat st_one_y1_50*.txt | grep '^cuts' > st_cuts.txt
echo "ended $(date '+%Y-%m-%d %H:%M:%S') Korea" >> strict.log; touch strict.done
