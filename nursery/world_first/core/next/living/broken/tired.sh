#!/bin/bash
# the drawing's own strongest rival hand (strike, one look late, whatever the slow wires had not foretold ; needs no quick wires) with an arm that tires: 15 settings, both rooms, 48 births, only its own life
cd /d/ATANOR-experiments/world-first/core/next/living/broken; F='-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -DRING="gear6.h"'
for t in .03 .1 .3 1 3; do for r in 500 2000 8000; do gcc $F -w -DN=64 -DLATE=1 -DSALT=0x51A7D0ull '-DHANDGETS(p,q)=(rest_*unsettled_(m,q))' -DTIRE=$t -DRECOVER=$r. shelf_theirs.c -o tu_${t}_$r.exe -lm; for q in 0 3; do ./go.sh tu_${q}_${t}_$r tu_${t}_$r.exe 60 4 4 4 .0125 152 .1 30 0 0 $q own; done; done; done; date
