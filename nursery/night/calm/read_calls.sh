# (lead) bash read_calls.sh RUN PART [LIVES WARM SEED]   life's called2.py on one of my runs ; the brains are copied first, so that no open file can disturb the run
S="WORK"; R=$1; P=$2; cd "$S/nursery/night/calm" && mkdir -p "read_$R" && cp "$R/d$P.pt" "read_$R/d$P.pt" || exit 1
cat > "read_$R/arms.py" <<'PY'
import sys, re, torch; R, P = sys.argv[1:]; M = len(torch.load(f'read_{R}/d{P}.pt', map_location='cpu', weights_only=False)); t = open(f'{R}.txt', encoding='utf-8').read(); a = re.findall(r'^   (\S+)\s+childhood', t[t.index('part 0 '):], re.M)[:M]; assert len(a) == M; torch.save(dict(arms=a), f'read_{R}/now.pt')
PY
PYTHONUTF8=1 python -B "read_$R/arms.py" $R $P || exit 1
cd "$S/nursery" && . body/oldenv.sh && export CPU=1 CUDA_VISIBLE_DEVICES=-1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 NET=fast9 THREADS=${THREADS:-4} && python -B ../room.py 2.5 0 lead-calls && python -B ../life_home/called2.py "../nursery/night/calm/read_$R" $P ${3:-64} ${4:-300} ${5:-1}
