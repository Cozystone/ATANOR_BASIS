#!/bin/bash
# all hands and wires on the sixth form of the law (gear6.h)
cd /d/ATANOR-experiments/world-first/core/next/living; F="-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -DRING=\"gear6.h\""
b(){ n=$1; shift; gcc $F -w -DN=64 "$@" shelf.c -o x_$n.exe -lm; }
b gear; b rest -DGEAR=0; b tape -DTAPE
b whole '-DHANDGETS(p,q)=(p)'; b settled '-DHANDGETS(p,q)=(q)'; b turned '-DHANDGETS(p,q)=((q)-(p))'
b echo '-DHANDGETS(p,q)=(last_[m])'; b surprise '-DHANDGETS(p,q)=(last_[m]-was_[m])'; b unsettled '-DHANDGETS(p,q)=(unsettled_(m,q))'; b lessS '-DHANDGETS(p,q)=(last_[m]-(q))'; b dice '-DHANDGETS(p,q)=(.6*dice_[m])'
for t in .03 .1 .3 1 3; do for r in 500 2000 8000; do b echotire_${t}_$r '-DHANDGETS(p,q)=(rest_*last_[m])' -DTIRE=$t -DRECOVER=$r.; b wholetire_${t}_$r '-DHANDGETS(p,q)=(rest_*(p))' -DTIRE=$t -DRECOVER=$r.; done; done
