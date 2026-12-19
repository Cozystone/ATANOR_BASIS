import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from plastic import predict
VARIANT="compressed" if "--compress" in sys.argv else "plastic"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from worlds import World, FAMILIES, first_contacts


def evaluate(task):
    family,seed,laws,modes=task
    life=World(family,seed,laws).life()
    X,Y=life['X'],life['Y']
    pos,law=life['pos'],life['law']
    late=law>=4*laws//5
    res={}
    for mode in modes:
        t=time.perf_counter()
        out=predict(X,Y,'net' if mode=='reset' else mode,pos==0 if mode=='reset' else None,
                    compress=VARIANT=='compressed' and mode!='previous')
        assert np.isfinite(out).all()
        err=(Y-out[:,0])**2
        alarm=out[:,1]>=0.5
        detect=np.bincount(law[alarm & (pos<3)],minlength=laws)>0
        losses=first_contacts(err,life)
        n=laws//5
        curve=np.bincount(pos[late],weights=err[late])[:32]/n
        res[mode]=dict(life=float(losses[-n:].mean()),curve=curve.tolist(),
             tenths=losses.reshape(10,-1).mean(1).tolist(),all_ticks=float(err.mean()),
             noise=float(out[late,2].mean()),rank=float(out[late,3].mean()),
             detected=int(detect[-n:].sum()),laws=n,fp=int((alarm&late&(pos>=3)).sum()),
             negative=int((late&(pos>=3)).sum()),seconds=time.perf_counter()-t,losses=losses.tolist())
    print(family,seed,{k:round(v['life'],3) for k,v in res.items()},flush=True)
    return dict(family=family,seed=seed,methods=res)


if __name__=='__main__':
    screen=sys.argv[1]=='screen'
    jobs=[(f,s,500 if screen else 2000,('net','previous') if screen and VARIANT=='compressed' else ('net',) if screen else
           (('net','frozen','plain','reset') if f=='features' else ('net','reset')))
          for f in (('features','stats') if screen and VARIANT=='compressed' else ('features',) if screen else ('features','subspace','sparse','stats','none'))
          for s in (range(1,7) if screen else range(11,17))]
    predict(np.eye(3),np.ones(3),compress=VARIANT=="compressed")
    with ProcessPoolExecutor(max_workers=5) as pool:
        for r in pool.map(evaluate,jobs):
            folder=HERE/'results'/VARIANT/sys.argv[1]
            folder.mkdir(parents=True,exist_ok=True)
            (folder/f"{r['family']}_{r['seed']}.json").write_text(json.dumps(r,allow_nan=False))
