#!/bin/bash
# does a faint sound in the room turn choosing into one endless hold?  half an hour, then a whole day
cd /d/ATANOR-experiments/world-first/core/next/living/broken
./go.sh lh_0_h10 cutmine.exe 0 30 1440 hiss=.1; ./go.sh lh_0_h15 cutmine.exe 0 30 1440 hiss=.15; ./go.sh lh_3_h15 cutmine.exe 3 30 1440 hiss=.15; ./go.sh lh_0_t5 cutmine.exe 0 30 1440 tick=.5; ./go.sh lh_0_none cutmine.exe 0 30 1440; date
