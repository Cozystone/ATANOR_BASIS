#!/bin/bash
# the two candidate hands and the best tired one, and the choosers, in every kind of room, forty-eight births.  fourth column: other's life
cd /d/ATANOR-experiments/world-first/core/next/living
F='-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -DRING="gear6.h"'
room(){ lab=$1; def="$2"; dust=$3; trick=$4; h0=$5
 for n in gear unsettled tired; do case $n in gear) H=;; unsettled) H='-DHANDGETS(p,q)=(unsettled_(m,q))';; tired) H='-DHANDGETS(p,q)=(rest_*last_[m]) -DTIRE=.1 -DRECOVER=8000.';; esac
  gcc $F -w -DN=64 $def $H shelf.c -o z_${lab}_$n.exe -lm
  if [ $n = gear ]; then W=own,other,lottery,perfect; else W=own; fi
  ./shelf.sh z_${lab}_$n.exe Z_${lab}_$n 60 4 4 4 .0125 $h0 .1 30 0 $dust $trick $W; done; }
case $1 in
a) room white "" 0 0 152; room late1 "-DLATE=1" 0 0 152; room late2 "-DLATE=2" 0 0 152; room late3 "-DLATE=3" 0 0 152;;
b) room evernew "" 0 1 152; room s5 "-DSMOOTH=.5" 0 2 152; room s7 "-DSMOOTH=.7" 0 2 152; room s8 "-DSMOOTH=.8" 0 2 152; room s9 "-DSMOOTH=.9" 0 2 152;;
c) room fast "-DFASTEST=2.5 -DSLOWEST=8" 0 0 152; room dust1 "" .1 0 152; room dust3 "" .3 0 152; room dust10 "" 1 0 152; room mixed "" 0 3 152;;
d) room h76 "" 0 0 76; room h304 "" 0 0 304; room late1s8 "-DLATE=1 -DSMOOTH=.8" 0 2 152; room late1new "-DLATE=1" 0 1 152;;
esac
