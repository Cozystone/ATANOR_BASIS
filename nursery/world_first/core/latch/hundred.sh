#!/bin/bash
# a hundred days on practice births 2001..2012 : the ring with the cutting line, and a tape with the same hand and catch
cd /d/ATANOR-experiments/world-first/core/latch; date '+start %H:%M:%S' > hundred.time
{ seq 2001 2012 | sed 's/^/a /'; seq 2001 2012 | sed 's/^/t /'; } | xargs -P 24 -L1 sh -c 'case $0 in a) ./ringyear.exe 100.1 $1 1 > y100_a_$1.txt;; t) ./ringyear_tape.exe 100.1 $1 1 > y100_t_$1.txt;; esac'
date '+end %H:%M:%S' >> hundred.time
