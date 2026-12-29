#!/bin/bash
# build.sh NAME : wires and tape ; stops if a build fails
cd /d/ATANOR-experiments/world-first/core/next/one_law || exit 1
F="-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math"
for x in "$@"; do gcc $F -w -DN=64 $x.c -o $x.exe -lm && gcc $F -w -DN=64 -DTAPE $x.c -o ${x}_tape.exe -lm || { echo "BUILD FAILED $x"; exit 1; }; done
