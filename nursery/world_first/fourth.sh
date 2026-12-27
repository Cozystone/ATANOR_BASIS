cd /d/ATANOR-experiments/world-first
until [ -f parts/old.eye ]; do sleep 5; done
rm data/eye.npy data/ear.npy      # made by prep.py today; the same clips are in parts/old now, the exam clips in data/exam_*
python -u live.py w4 5001 8000 96 > out/w4.txt 2>&1; python -u exam.py w4 18000 > out/w4_exam.txt 2>&1; grep -v Warn out/w4_exam.txt; ON=lived python -u exam.py w4 1000 2>&1 | grep "2 sound"
