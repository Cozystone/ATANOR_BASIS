#!/bin/sh
# run_job.sh PROGRAM ARGS... OUTFILE  : one life, its lines appended to out/OUTFILE
for o; do :; done
n=$(($#-1)); set -- $(echo "$@" | cut -d' ' -f1-$n) ; p=$1; shift
./$p "$@" > "out/part_$$.txt" 2>&1; cat "out/part_$$.txt" >> "out/$o"; rm "out/part_$$.txt"
