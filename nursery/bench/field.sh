cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; . body/oldenv.sh; export PYTHONUTF8=1 NET=fast9
FROM=out/snap/one5_yIL892ADGHKNPRJm_SEED_u300.pt EVERY=50 LR=.0008 MIX="-:2048:64:.95,@:384:256:$2" python fast9/anyroom.py $1 yIL892ADGHKNPRJm 1901858568 200 2048 9917 4283 4284 4285 4286 > trial/$1.out 2>&1; tail -3 trial/$1.out
