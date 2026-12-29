#!/bin/bash
# cc.sh EXE TAG HOURS S G DULL R what... : births $B (default 2001..2016), eight at a time.  what: 0..8 = HOW with its own hand ; h1..h4 = rival hands ; off ; held ; hoff / hheld with AT
X=$1; TAG=$2; H=$3; S=$4; G=$5; U=$6; R=$7; shift 7; B="${B:-$(seq 2001 2016)}"
go(){ name=$1; shift; echo "$B" | xargs -P 8 -I{} ./$X $H {} {} "$@" | sort > out/${TAG}_$name.txt; }
for q in "$@"; do case $q in off) go off 0 0 $S $G $U $R 0 0;; held) go held 0 0 $S $G $U $R 1 1;; h[1-4]) go $q 0 ${q#h} $S $G $U $R;; offat*) go $q 0 0 $S $G $U $R 0 0 ${q#offat};; heldat*) go $q 0 0 $S $G $U $R 1 1 ${q#heldat};; new*) go $q 0 0 $S $G $U $R 1 0 -${q#new};; offnew*) go $q 0 0 $S $G $U $R 0 0 -${q#offnew};; *) go $q $q 0 $S $G $U $R;; esac; done
