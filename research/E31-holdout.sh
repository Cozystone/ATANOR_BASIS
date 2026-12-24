export SPAN=1,1024 NOV=1 REST=64 TR=16 ORG=organ37 POOL=0 SPLIT=0 OMP_NUM_THREADS=2 N=32; mkdir -p tmp/z1
one() { env WAKE=$1 REV=$2 nice -n 19 python holdout.py $3 $4 2>&1 | grep -v -i warn | tail -n 1 > tmp/z1/$4_$1_$2_$3.txt; }; export -f one
for ty in rhythm hunger lived moved; do for wi in 78 79 80 81; do for a in "2 0" ".4 0" "2 1" ".4 1"; do echo "one $a $wi $ty"; done; done; done | xargs -P 14 -I{} bash -c "{}"
