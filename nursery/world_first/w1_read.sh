cd /d/ATANOR-experiments/world-first; export PYTHONUTF8=1
until grep -q " END" out/w1.txt; do if ! grep -q " END" out/w1.txt && [ $(( $(date +%s) - $(stat -c %Y out/w1.txt) )) -gt 900 ]; then echo "w1 went silent"; tail -5 out/w1.txt | cut -c1-300; exit 1; fi; sleep 20; done
sleep 20; export OMP_NUM_THREADS=1
python toddler_set.py ask 92 768 > out/askset_92.txt 2>&1
python - <<'P'
import askread as A,numpy as np
X=A.load(92); np.savez(A.O+'tinyask_92.npz',B=np.stack([np.concatenate([x[1][:,-1,64:96],x[1][:,:,96:118].astype(float).mean(1)],1) for x in X]).astype(np.uint8),D=np.stack([x[2] for x in X]),Y=A.truth(X))
P
OMP_NUM_THREADS=10 python tiny.py read 92 1 2 3 4 > out/tinyread_92.txt 2>&1
OMP_NUM_THREADS=8 WHOLE=1 python askread.py 92 w1 > out/askread_92.txt 2>&1
cat out/askread_92.txt out/tinyread_92.txt; grep "of its own body" out/w1.txt | tail -1
