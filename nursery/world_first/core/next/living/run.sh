#!/bin/bash
# run.sh EXE LABEL MINUTES K KN MODE KEEP H0 THR ... : practice births 2001..2048 (or $S), ten at once, one file per birth
cd /d/ATANOR-experiments/world-first/core/next/living; mkdir -p out; exe=$1; lab=$2; shift 2; min=$1; shift; echo "${S:-$(seq 2001 2048)}" | xargs -P 10 -I{} sh -c "./$exe $min {} $* > out/${lab}_{}.txt"; for s in ${S:-$(seq 2001 2048)}; do cat out/${lab}_$s.txt; done > t_$lab.txt
