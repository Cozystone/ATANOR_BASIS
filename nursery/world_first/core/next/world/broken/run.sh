#!/bin/bash
# run.sh TAG key=value ... : births $B (2001..2048), eight at a time, program $X
T=$1; shift; B="${B:-$(seq 2001 2048)}"; X="${X:-brk.exe}"
echo "$B" | xargs -P 8 -I{} ./$X birth={} "$@" | sort > out/$T.txt
