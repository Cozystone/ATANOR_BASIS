# bash watch.sh OUT SOUND BACK STEPS : wakes me when an unseen-scene reading passes either mark, when STEPS have gone, or when the life falls silent for 12 minutes
cd /d/ATANOR-experiments/world-first
while true; do
  sleep 30; r=$(grep "own sound of 100" $1 | tail -1); s=$(grep -oE "^[0-9:]+ [0-9]+ " $1 | tail -1 | awk '{print $2}')
  echo "$r" | awk -v a=$2 -v b=$3 '{for(i=1;i<=NF;i++){if($i=="100")x=$(i+1);if($i=="backwards")y=$(i+1)} exit !(x>=a||y>=b)}' && { echo "a mark passed"; break; }
  [ "${s:-0}" -ge $4 ] && { echo "steps gone"; break; }
  [ $(( $(date +%s) - $(stat -c %Y $1) )) -gt 720 ] && { echo "silent for 12 minutes"; break; }
  grep -q " END" $1 && { echo ended; break; }
done
date; grep "own sound of 100" $1 | tail -8; tail -2 $1 | cut -c1-300; cat out/gather.txt | tail -4; df -h /d | tail -1
