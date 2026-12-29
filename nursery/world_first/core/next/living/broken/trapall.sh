#!/bin/bash
cd /d/ATANOR-experiments/world-first/core/next/living/broken; export S="$(seq 2001 2024)"
for s in .003 .01 .03; do for y in 0 1; do ./go.sh trap_${s}_$y trap.exe 24 $s 3 $y; done; done; date
