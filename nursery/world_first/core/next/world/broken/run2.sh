#!/bin/bash
# run2.sh TAG key=value ... : births $B, $J at a time, program $X
T=$1; shift; B="${B:-$(seq 2001 2048)}"; X="${X:-brk2.exe}"; J="${J:-2}"
echo "$B" | xargs -P $J -I{} ./$X birth={} "$@" | sort > out/$T.txt
