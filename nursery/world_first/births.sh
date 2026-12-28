cd /d/ATANOR-experiments/world-first; export ARM=1 MEMORY=1 CHANGE=1 MINE=1
RETINA=3 python -u go.py grow b3 5006 blank 6000 > out/b3.txt 2>&1 &
sleep 15; CERE=1 python -u go.py grow b2 5006 blank 6000 > out/b2.txt 2>&1 &
wait
