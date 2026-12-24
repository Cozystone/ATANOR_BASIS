# the replacement exam (lines of 21:46 and 22:25): certainty organ39 (errors on the feeling, no reach) against organ35 (waking rule), wirings 86-89, never used before
export NOV=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 FIRM=4.3; mkdir -p tmp/f5
job() { v=$1; w=$2; k=$3; case $v in own) export ORG=organ39;; wake) export ORG=organ35 WAKE=.4 REST=64 TR=16 SPAN=1,1024;; none) export ORG=organ35 WAKE=2 SPAN=1,1024;; esac
  case $k in turn) N=48 NEVER=8 TURNS=2 KK=look OFF=128 OUTN=f5_${v}_$w python ruler2.py $w 6;; noise) N=48 NOISE=.1 OUTN=f5n_${v}_$w python ruler2.py $w 8;; *) N=32 python holdout.py $w $k;; esac 2>&1 | grep -v -i warn > tmp/f5/${k}_${v}_$w.txt; }
export -f job
{ for k in moved rhythm hunger lived turn noise; do for w in 86 87 88 89; do for v in own wake; do echo $v $w $k; done; done; done; } | nice -n 5 xargs -P 8 -L 1 bash -c 'job $0 $1 $2'
