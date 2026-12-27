# wakes me when a3 foresees by change at .70 or more after 240 looks, when a lesson breaks (scenes under .5), when a3 and a2 end, at silence, or when the disk runs low
cd /d/ATANOR-experiments/world-first; sleep 300
while true; do sleep 30; hit=0
  x=$(grep "my hand" out/a3.txt | tail -1 | sed 's/.*foresees: //' | awk '{print $4}'); awk -v x=${x:-0} 'BEGIN{exit !(x>=.70)}' && { echo "a3 found something"; hit=1; }
  for n in a3 a2 m2; do y=$(grep "next of" out/$n.txt | tail -1 | grep -oE "768 [0-9.]+" | cut -c5-); awk -v y=${y:-1} 'BEGIN{exit !(y<.5)}' && { echo "$n broken"; hit=1; }; grep -q " END" out/$n.txt || [ $(( $(date +%s) - $(stat -c %Y out/$n.txt) )) -lt 600 ] || { echo "$n silent"; hit=1; }; done
  grep -q " END" out/a3.txt && grep -q " END" out/a2.txt && { echo both ended; hit=1; }
  [ $(df -k /d | tail -1 | awk '{print $4}') -lt 12000000 ] && { echo "disk low"; hit=1; }
  [ $hit = 1 ] && break
done
date; for n in a3 a2 m2; do echo == $n; grep "my hand" out/$n.txt | tail -9 | cut -c1-330; tail -1 out/$n.txt | cut -c1-260; done; df -h /d | tail -1
