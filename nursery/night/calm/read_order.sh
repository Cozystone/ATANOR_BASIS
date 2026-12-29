# (lead, 06:20) is the way food goes round at home in the LINKS after the day (life's order.py, newborn memory, harm by lot)?   bash read_order.sh RUN PART [LIVES 48] [SPAN 1200] [SEED 26]
S="WORK"; cd "$S/nursery"; . body/oldenv.sh; export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 CPU=1 CUDA_VISIBLE_DEVICES=-1 NET=fast9
mkdir -p "$S/life_home/read_$1"; cp "$S/nursery/night/calm/$1/d$2.pt" "$S/life_home/read_$1/d$2.pt"; cp "$S/nursery/night/calm/$1/now.pt" "$S/life_home/read_$1/now.pt"
python -B "$S/room.py" 2 0 lead-order-read || exit 1
STATE="$S/nursery/night/calm/$1_state.pt" THREADS=4 python -B "$S/life_home/order.py" read_$1 $2 ${3:-48} ${4:-1200} ${5:-26}
