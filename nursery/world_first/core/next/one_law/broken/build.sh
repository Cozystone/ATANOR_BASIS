#!/bin/bash
# build.sh : all forms of the law with one world program ; stops if a build fails
cd /d/ATANOR-experiments/world-first/core/next/one_law/broken || exit 1
F="-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math"
b(){ gcc $F -w "$@" -lm || { echo "BUILD FAILED $*"; exit 1; }; }
for x in "$@"; do
  b $x.c -o $x.exe
  b -DFROZEN $x.c -o ${x}_frozen.exe
  b -DBOOK $x.c -o ${x}_book.exe
  b -DREWARD $x.c -o ${x}_reward.exe
  echo built $x
done
