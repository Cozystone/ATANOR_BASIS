# the first hours of the frozen form on practice births.  bash first.sh PARALLEL
cd /d/ATANOR-experiments/world-first/core/howl; B="$(seq 2001 2048)"; H="$(seq 2001 2024)"; P=${1:-24}
echo "$B" | xargs -P $P -I{} ./prove.exe {} | sort > w_prove.txt; echo "$H" | xargs -P $P -I{} ./prove_tape.exe {} | sort > w_prove_tape.txt
echo "$B" | xargs -P $P -I{} ./ring2.exe {} | sort > w_ring2.txt; echo "$H" | xargs -P $P -I{} ./ring2_tape.exe {} | sort > w_ring2_tape.txt
echo "$B" | xargs -P $P -I{} ./illness.exe {} | sort > w_ill.txt; echo "$H" | xargs -P $P -I{} ./illness_tape.exe {} | sort > w_ill_tape.txt
echo "$H" | xargs -P $P -I{} ./room.exe 2 {} 0 1 .6 | sort > w_room.txt; echo "$H" | xargs -P $P -I{} ./room.exe 2 {} 1 1 .6 | sort > w_room_held.txt; echo "$H" | xargs -P $P -I{} ./room.exe 2 {} 0 0 .6 | sort > w_room_off.txt; echo "$H" | xargs -P $P -I{} ./room_tape.exe 2 {} 0 1 .6 | sort > w_room_tape.txt
