#!/bin/bash
# rr.sh EXE TAG HOURS K U LEARN CUT MM HOW... : births 2001..2016, eight at a time
X=$1; TAG=$2; H=$3; K=$4; U=$5; shift 5; B="${BIRTHS:-$(seq 2001 2016)}"
for how in "$@"; do
 case $how in off) echo "$B" | xargs -P 8 -I{} ./$X $H {} {} 0 $K $U 0 | sort > out/${TAG}_off.txt;; held) echo "$B" | xargs -P 8 -I{} ./$X $H {} {} 0 $K $U 1 1 | sort > out/${TAG}_held.txt;;
 p*) m=${how#p}; echo "$B" | xargs -P 8 -I{} ./$X $H {} {} 3 $K $U 1 0 $m | sort > out/${TAG}_$how.txt;;
 *) echo "$B" | xargs -P 8 -I{} ./$X $H {} {} $how $K $U 1 0 | sort > out/${TAG}_$how.txt;; esac
done
