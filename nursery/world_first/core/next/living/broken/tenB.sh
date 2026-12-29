#!/bin/bash
# ten reckoned days on a shelf whose oldest tune is renewed all the time, 24 births: own hand and lottery
cd /d/ATANOR-experiments/world-first/core/next/living/broken; export S="$(seq 2001 2024)"
for y in 0 1; do ./go.sh age_s_$y age.exe 10 2 2 4 3 120 $y; done; date
