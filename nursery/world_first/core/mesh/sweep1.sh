# Which cells can hold a light in mind, and which can tell "with this tune left, with that one right"?  Practice births 2001-2008, two thirds of a day each.
cd /d/ATANOR-experiments/world-first/core/mesh; rm -f sweep1.txt sweep1.done
{ for n in 256 512; do for sd in 2001 2002 2003 2004 2005 2006 2007 2008; do for s in 20 100 500 2000; do for k in "64 0" "0 1"; do for q in 0 .05; do
  [ $n = 512 ] && [ $sd -gt 2004 ] && continue
  echo "bend $n $k $s $q 0 0 $sd"; for g in "40 80" "100 200" "300 400"; do echo "hold $n $k $s $q $g $sd"; done; done; done; done; done; done; } | xargs -P 20 -L 1 bash one.sh >> sweep1.txt 2>&1
date > sweep1.done
