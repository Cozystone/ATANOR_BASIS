# bash tmp/palm.sh   the twin of craftnear whose palm feels what it holds
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; . body/oldenv.sh; export PYTHONUTF8=1 NET=fast9 PALM=1
FROM=out/snap/fieldnear_yIL892ADGHKNPRJm_SEED_u200.pt EVERY=50 LR=.0008 MIX="-:2048:64:.95,@:128:256:.90,+:384:256:.90" python fast9/anyroom.py palm yIL892ADGHKNPRJm 1901858568 200 2048 9918 4283 4284 4285 4286 > trial/palm.out 2>&1; tail -3 trial/palm.out
