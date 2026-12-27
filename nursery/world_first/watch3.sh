# wakes me when either child finds its hand out in new worlds (.60 after 240 looks), when both ended, or when something falls silent or the disk or memory runs low
cd /d/ATANOR-experiments/world-first; sleep 120
while true; do sleep 30; hit=0
  for n in h2 h3; do x=$(grep "my hand" out/$n.txt | tail -1 | grep -oE "looks: [0-9. ]+" | awk '{print $5}'); awk -v x=${x:-0} 'BEGIN{exit !(x>=.60)}' && { echo "$n found something"; hit=1; }; grep -q " END" out/$n.txt || [ $(( $(date +%s) - $(stat -c %Y out/$n.txt) )) -lt 600 ] || { echo "$n silent"; hit=1; }; done
  grep -q " END" out/h2.txt && grep -q " END" out/h3.txt && { echo both ended; hit=1; }
  [ $(df -k /d | tail -1 | awk '{print $4}') -lt 12000000 ] && { echo "disk low"; hit=1; }
  [ $hit = 1 ] && break
done
date; for n in h2 h3; do echo == $n; grep "my hand" out/$n.txt | cut -c1-200; tail -1 out/$n.txt | cut -c1-230; done; echo == h1; grep "whose doing" out/h1.txt | tail -2 | cut -c1-160; tail -1 out/h1.txt | cut -c1-60; df -h /d | tail -1
