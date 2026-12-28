#!/bin/bash
# Four births with four places, and the clock with as many copies, grown on in five-minute lives (12-29)
cd /d/ATANOR-experiments/world-first; export PYTHONUTF8=1 OMP_NUM_THREADS=2 BS=64
until [ -f out/many_rear.npz ]; do sleep 20; done; sleep 10; date
H(){ PLACES=4 LAG=8 EDGE=2 SLOW=.8 TAG=homesm python manybrain.py homes keeps_$1 $1 900 > out/homesm_$1.txt 2>&1; }
C(){ SLOTS=$2 EVERY=$3 TAG=$4 python manybrain.py keeps keeps_$1 $1 900 > out/$4_$1.txt 2>&1; }
H 11 & H 12 & C 11 4 36 clockfour & wait; date
H 13 & H 14 & C 12 4 36 clockfour & wait; date
C 11 8 12 clockeight & TAG=grum python manybrain.py gru gru_21 21 3000 > out/grum_21.txt 2>&1 & TAG=pagesm python manybrain.py pages pages_21 21 3000 > out/pagesm_21.txt 2>&1 & wait; date
tail -n 3 out/homesm_*.txt out/clock*_*.txt out/grum_21.txt out/pagesm_21.txt; ls -la out/long_homesm_* out/long_clock* out/long_grum* out/long_pagesm*
