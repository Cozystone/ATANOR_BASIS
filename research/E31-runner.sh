# one job at a time from queue.txt (lines may be added while it runs); ends after 10 idle minutes
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; idle=0
while [ $idle -lt 60 ]; do
  j=$(head -n 1 queue.txt); if [ -z "$j" ]; then idle=$((idle+1)); sleep 10; continue; fi; idle=0; sed -i 1d queue.txt; echo "$(date +%T) $j"; bash lane.sh $j
done
