# bash watch2.sh NAME MARK STEPS : wakes me when the hand's reading in worlds never lived passes MARK, when STEPS stretches have gone, when it ends or falls silent
cd /d/ATANOR-experiments/world-first; f=out/$1.txt
while true; do sleep 30
  x=$(grep "whose doing, worlds never" $f | tail -1 | grep -oE "never lived [0-9.]+" | awk '{print $3}'); s=$(grep -oE " [0-9]+/12000" $f | tail -1 | tr -d ' ' | cut -d/ -f1)
  awk -v x=${x:-0} -v m=$2 'BEGIN{exit !(x>=m)}' && { echo "mark passed"; break; }
  [ ${s:-0} -ge $3 ] && { echo "stretches gone"; break; }
  grep -q " END" $f && { echo ended; break; }
  [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 900 ] && { echo "silent for 15 minutes"; break; }
done
date; for f in h1 h0; do echo == $f; grep "whose doing, worlds" out/$f.txt | tail -8; grep "next of" out/$f.txt | tail -1 | cut -c1-280; done; tail -4 out/gather.txt; df -h /d | tail -1
