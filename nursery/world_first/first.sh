cd /d/ATANOR-experiments/world-first; N=/d/claude-tmp/claude/s/395610002517/scratchpad/nursery/trial
until grep -q END out/prep.txt && grep -q " END on3_cut" $N/on3_cut.out; do sleep 5; done
python -u rear.py w1 5001 30 96 > out/w1.txt 2>&1; python -u exam.py w1 > out/w1_exam.txt 2>&1; grep -v Warn out/w1_exam.txt
