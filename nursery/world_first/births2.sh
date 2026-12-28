cd /d/ATANOR-experiments/world-first; export ARM=1 MEMORY=1 CHANGE=1 MINE=1 RETINA=3
python -u go.py grow b5 5007 blank 6000 > out/b5.txt 2>&1 &
sleep 15; python -u go.py grow b6 5008 blank 6000 > out/b6.txt 2>&1 &
wait
