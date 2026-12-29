#!/bin/bash
# go.sh LABEL EXE ARGS... : births 2001..2048 (or $S), ten at once, EXE SEED ARGS -> out/LABEL_SEED.txt, all together in LABEL.txt
cd /d/ATANOR-experiments/world-first/core/next/living/broken; lab=$1; exe=$2; shift 2
echo "${S:-$(seq 2001 2048)}" | xargs -P ${P:-10} -I{} sh -c "./$exe {} $* > out/${lab}_{}.txt"
for s in ${S:-$(seq 2001 2048)}; do cat out/${lab}_$s.txt; done > $lab.txt
