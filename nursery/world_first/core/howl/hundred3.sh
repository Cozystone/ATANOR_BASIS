cd /d/ATANOR-experiments/world-first/core/howl; echo "start $(date '+%H:%M:%S') $(sha256sum howl.h | cut -c1-12)" > w100.time
{ seq 2001 2012 | sed 's/^/a /'; seq 2001 2012 | sed 's/^/t /'; seq 2001 2012 | sed 's/^/h /'; } | xargs -P 29 -L1 sh -c 'case $0 in a) ./ringyear.exe 100.1 $1 1 > w100_a_$1.txt;; t) ./ringyear_tape.exe 100.1 $1 1 > w100_t_$1.txt;; h) ./ringyear.exe 100.1 $1 4 > w100_h_$1.txt;; esac'
echo "end $(date '+%H:%M:%S')" >> w100.time
