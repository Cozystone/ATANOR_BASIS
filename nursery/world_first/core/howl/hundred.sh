cd /d/ATANOR-experiments/world-first/core/howl; echo "start $(date '+%H:%M:%S')" > n100.time
{ seq 2001 2012 | sed 's/^/a /'; seq 2001 2012 | sed 's/^/b /'; seq 2001 2006 | sed 's/^/t /'; } | xargs -P 30 -L1 sh -c 'case $0 in a) ./n_year.exe 100.1 $1 1 > n100_a_$1.txt;; b) ./t_y_p1k.0025.exe 100.1 $1 1 > n100_b_$1.txt;; t) ./n_year_tape.exe 100.1 $1 1 > n100_t_$1.txt;; esac'
echo "end $(date '+%H:%M:%S')" >> n100.time
