"""Interchange fixture and precommitted representative selection. No sealed inputs."""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
from pathlib import Path
from lineage import np,json,read,version,save

SEED=20261220
DEST=Path(__file__).resolve().parent/'handoff'
GROUPS=12


def encode(g):
    b=g.astype('<u4').tobytes()
    assert len(b)==128
    return dict(hex=b.hex(),sha256=hashlib.sha256(b).hexdigest())


def fixture():
    from bench import cp,run,reference,genomes,worlds
    g=np.concatenate([genomes(3,k,8100) for k in (12,24)])
    w=worlds(1,64,.7,8484)
    q,l=run('warp',cp.asarray(g),cp.asarray(w))
    rq,rl=reference(g,w)
    assert np.max(abs(l.get()-rl))<1e-5 and np.max(abs(q.get()-rq))<1e-5
    save(DEST/'fixture.json',dict(genomes=[encode(a) for a in g],xy=w[0].tolist(),
         gpu_mse=l.get().tolist(),cpu64_mse=rl.tolist(),gpu_state=q.get().tolist()))


def export(folder):
    from bench import cp,run
    from lineage import data
    cfg=json.loads((folder/'config.json').read_text())
    assert (cfg['seed'],cfg['groups'],cfg['count'],cfg['version'])==(SEED,128,1000,version())
    reps=[]
    for t in (0,999):
        rows=read(folder,t)[:GROUPS*512]
        g=cp.asarray(np.ascontiguousarray(rows['dna']))
        losses=[]
        for i in range(32):
            w=data(GROUPS,1024,(.2,.8)[i%2],SEED,811,i)
            losses.append(run('warp',g,cp.asarray(w))[1].get())
        scores=np.mean(losses,axis=0,dtype=np.float64).reshape(GROUPS,512)
        assert np.isfinite(scores).all()
        for group,local in enumerate(scores.argmin(1)):
            idx=int(group*512+local)
            r=rows[idx]
            reps.append(dict(group=group,generation=t,id=idx,root=int(r['root']),
                             development_mse=float(scores[group,local]),**encode(r['dna'])))
    out=DEST/'representatives.json'
    if out.exists():
        raise FileExistsError(out)
    digest=hashlib.sha256(b''.join(bytes.fromhex(x['hex']) for x in reps)).hexdigest()
    save(out,dict(config=cfg,sha256_concatenated=digest,representatives=reps))
    print(digest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--fixture',action='store_true')
    group.add_argument('--export',type=Path)
    opts=p.parse_args()
    if opts.fixture:
        fixture()
    else:
        export(opts.export)
