#!/bin/bash
cd /d/ATANOR-experiments/world-first/core/next/living/broken
for r in 0 3; do ./go.sh cm_${r}_short cutmine.exe $r 30 30; ./go.sh cm_${r}_long cutmine.exe $r 30 240; ./go.sh cm_${r}_hiss cutmine.exe $r 30 30 hiss=.15; ./go.sh cm_${r}_tick cutmine.exe $r 30 30 tick=.5; done
./go.sh cm_0_ring cutmine_ring.exe 0 30 30; ./go.sh cm_0_ringhiss cutmine_ring.exe 0 30 30 hiss=.15; ./go.sh cm_0_ringtick cutmine_ring.exe 0 30 30 tick=.5
for e in lock lock_ring; do ./go.sh ${e}_quiet $e.exe 4 0 1; ./go.sh ${e}_toys $e.exe 4 1 1; ./go.sh ${e}_hiss $e.exe 4 0 1 hiss=.1; ./go.sh ${e}_flip $e.exe 4 1 2; ./go.sh ${e}_twice $e.exe 4 1 3; ./go.sh ${e}_half $e.exe 4 1 4; done; date
