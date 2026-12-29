#!/bin/bash
# shelf.sh EXE LABEL MINUTES NEW OLD HISS KEEP H0 THR NURSERY SHARED DUST TRICK ONLY : births 2001..2048 (or $S), ten at once, one file per birth
cd /d/ATANOR-experiments/world-first/core/next/living; mkdir -p out; exe=$1; lab=$2; shift 2; echo "${S:-$(seq 2001 2048)}" | xargs -P 10 -I{} sh -c "./$exe {} $* > out/${lab}_{}.txt"; for s in ${S:-$(seq 2001 2048)}; do cat out/${lab}_$s.txt; done > r_$lab.txt
