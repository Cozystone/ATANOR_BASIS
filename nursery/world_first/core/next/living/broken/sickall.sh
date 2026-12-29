#!/bin/bash
cd /d/ATANOR-experiments/world-first/core/next/living/broken
for r in 0 3; do for q in none hiss=.05 hiss=.1 hiss=.15 hiss=.2 tick=.5 tick=1 bells=1 heavy=.5 heavy=.8 uneven=.05 uneven=.2 uneven=.5 loudnew=.7 loudnew=.5 loudhiss=1.5 loudhiss=2 spread=.5; do ./go.sh sick_${r}_$q sick.exe $r 60 $q; done; done; date
