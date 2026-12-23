# waits for the open infants to end, then: seasons (half of all lives in one weak room, with a new shelter) from their brains
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery
until [ $(grep -c "STOP" trial/open.out) -ge 3 ] || grep -q Traceback trial/open.out; do sleep 5; done
for s in 81 82 83; do cp out/infopen-unit_ADGHKNPR_$s.* out/keep/; cp out/infopen-unit_ADGHKNPR_$s.pt out/Ounit$s.pt; done
printf 'season unit 81 333 ADGHKNPR 1600 0 Ounit81:0\nseason unit 82 333 ADGHKNPR 1600 0 Ounit82:0\nseason unit 83 333 ADGHKNPR 1600 0 Ounit83:0\n' > season.txt
SEASON=74 SHELTER=.54 BARS='A.61' EXAM=ADGHKNPR HUNGRY=D HUNGER=2 QUEUE=season.txt LIVES=8192 MICRO=4 EVERY=37 CARE=2 GAM=.95 python flock.py 3 > trial/season.out 2>&1
tail -n 4 trial/season.out
