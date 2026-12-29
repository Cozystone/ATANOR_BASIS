#!/bin/bash
# run_wakes.sh EXE TAG HOURS what... : births $B, eight at a time.  what: 0..6 = HOW ; off ; held ; offmid ; heldmid (from half of the life on)
X=$1; T=$2; H=$3; shift 3; B="${B:-$(seq 2001 2048)}"; mid=$(python -c "print($H/2)")
go(){ n=$1; shift; echo "$B" | xargs -P 8 -I{} ./$X $H {} "$@" | sort > out/${T}_$n.txt; }
for q in "$@"; do case $q in off) go off 0 0 0 0;; held) go held 0 1 1 0;; offmid) go offmid 0 0 0 $mid;; heldmid) go heldmid 0 1 1 $mid;; *) go $q $q;; esac; done
