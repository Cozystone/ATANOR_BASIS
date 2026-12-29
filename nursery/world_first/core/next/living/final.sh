#!/bin/bash
# The last table, on shelves never looked at before (SALT), written down before it was run (12-29, evening Korea).
#   being   gear6.h, nothing changed any more.   body  its sound comes one look (.13 s) after the movement.   toys KEEP .0125 (= .1 for one push a second), H0 152 looks (20 s), THR .1.   nursery 30 min, then 60 min.
#   room A  4 new tunes, 4 old ones, 4 white hisses.     room B  the same tunes, and four different things that cannot be known: white hiss, a murmur (.7), a slower murmur (.9), a voice that never sings the same twice.
#   holds   if in BOTH rooms the own life beats the lottery and the life copied from the other birth, each in at least 36 of 48 births, by at least .08 of settled likeness on the new tunes ;
#           and if learning switched off makes the hand do something else, and the hand held leaves every wire bit for bit where it was.
#   the strongest rival hand is the best of all rival hands in that room, whatever it is ; the tired hands get thirty settings and the best counts.
cd /d/ATANOR-experiments/world-first/core/next/living
F='-O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -DRING="gear6.h"'; SALT=${SALT:-0x51A7D0ull}; TAG=${TAG:-}
b(){ n=$1; shift; gcc $F -w -DN=64 -DLATE=1 -DSALT=$SALT "$@" shelf.c -o q${TAG}_$n.exe -lm; }
case $1 in
build) b gear; b rest -DGEAR=0; b tape -DTAPE; b whole '-DHANDGETS(p,q)=(p)'; b settled '-DHANDGETS(p,q)=(q)'; b turned '-DHANDGETS(p,q)=((q)-(p))'; b echo '-DHANDGETS(p,q)=(last_[m])'; b surprise '-DHANDGETS(p,q)=(last_[m]-was_[m])'; b unsettled '-DHANDGETS(p,q)=(unsettled_(m,q))'; b lessS '-DHANDGETS(p,q)=(last_[m]-(q))'; b ahead '-DHANDGETS(p,q)=((p)-last_[m])'; b dice '-DHANDGETS(p,q)=(.6*dice_[m])'
  for t in .03 .1 .3 1 3; do for r in 500 2000 8000; do b echotire_${t}_$r '-DHANDGETS(p,q)=(rest_*last_[m])' -DTIRE=$t -DRECOVER=$r.; b wholetire_${t}_$r '-DHANDGETS(p,q)=(rest_*(p))' -DTIRE=$t -DRECOVER=$r.; done; done;;
A|B) t=0; [ $1 = B ] && t=3; ./shelf.sh q${TAG}_gear.exe Q${TAG}$1_gear 60 4 4 4 .0125 152 .1 30 0 0 $t
  for n in tape unsettled; do ./shelf.sh q${TAG}_$n.exe Q${TAG}$1_$n 60 4 4 4 .0125 152 .1 30 0 0 $t own,other,off,never,lottery; done
  for n in rest whole settled turned echo surprise lessS ahead dice; do ./shelf.sh q${TAG}_$n.exe Q${TAG}$1_$n 60 4 4 4 .0125 152 .1 30 0 0 $t own; done;;
tiredA|tiredB) r=${1#tired}; t=0; [ $r = B ] && t=3; for q in echotire wholetire; do for a in .03 .1 .3 1 3; do for e in 500 2000 8000; do ./shelf.sh q${TAG}_${q}_${a}_$e.exe Q${TAG}${r}_${q}_${a}_$e 60 4 4 4 .0125 152 .1 30 0 0 $t own; done; done; done;;
esac
