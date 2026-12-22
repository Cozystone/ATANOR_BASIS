# lane.sh TAG NET SEED UPS KINDS...  : one after another on one lane
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; mkdir -p trial/p; [ "${1#long}" != "$1" ] && export PATIENCE=9999
export CARE=${CARE-4} GAM=${GAM-.95} TAG=$1 NET=$2; S=$3; U=$4; shift 4
for k in "$@"; do python infant3.py grow $k $S $U > trial/p/${TAG}_${k}_$S.log 2>&1; tail -n 2 trial/p/${TAG}_${k}_$S.log | cut -c1-260; done
