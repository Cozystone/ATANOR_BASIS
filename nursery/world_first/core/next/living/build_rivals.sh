#!/bin/bash
cd /d/ATANOR-experiments/world-first/core/next/living; F="-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math"
b(){ n=$1; shift; gcc $F -w -DN=64 "$@" toys.c -o v_$n.exe -lm; }
b gear; b ring -DGEAR=0; b tape -DTAPE
b whole '-DHANDGETS(p,q)=(p)'; b settled '-DHANDGETS(p,q)=(q)'; b turned '-DHANDGETS(p,q)=((q)-(p))'
b echo '-DHANDGETS(p,q)=(last_[m])'; b surprise '-DHANDGETS(p,q)=(last_[m]-was_[m])'; b lack '-DHANDGETS(p,q)=(was_[m]-last_[m])'
b dice '-DHANDGETS(p,q)=(.6*dice_[m])'
b echotire1 '-DHANDGETS(p,q)=(rest_*last_[m])' -DTIRE=.001; b echotire3 '-DHANDGETS(p,q)=(rest_*last_[m])' -DTIRE=.003; b echotire10 '-DHANDGETS(p,q)=(rest_*last_[m])' -DTIRE=.01
b wholetire1 '-DHANDGETS(p,q)=(rest_*(p))' -DTIRE=.001; b wholetire3 '-DHANDGETS(p,q)=(rest_*(p))' -DTIRE=.003; b wholetire10 '-DHANDGETS(p,q)=(rest_*(p))' -DTIRE=.01
