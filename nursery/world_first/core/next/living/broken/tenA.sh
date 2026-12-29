#!/bin/bash
cd /d/ATANOR-experiments/world-first/core/next/living/broken; export S="$(seq 2001 2024)"
for r in $1; do for y in 0 1; do ./go.sh ten_${r}_$y long.exe $r 10 $y; done; done; date
