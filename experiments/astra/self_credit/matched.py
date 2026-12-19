"""Post-hoc matched count check, identical tags and observations, no retuning."""
from audit import World, np, json, Path, tags, score
runs=json.loads(Path('scores.json').read_text())
print('per-life rows: version or revision, oracle / immediate / delayed first / adjacent first / constant negative accuracy / tag count')
for run in runs:
    Xy=World('features',run['seed']).life()
    X,Y=Xy['X'],Xy['Y']
    rows=run['rows']
    W=tags(X,Y,np.array([r['t'] for r in rows]))
    for r,w in zip(rows,W):
        t=r['start']
        r['first'],r['adj1']=score(X[t:t+3],Y[t:t+3],w)
    wt=np.array([r['j'] for r in rows])
    for key in ('version','revision'):
        def get(name):
            v=np.array([r[name] for r in rows])
            return v[:,1] if key=='version' else v[:,1]-v[:,0]
        avg=lambda x:np.average(x,weights=wt)
        print(run['seed'],key,*(round(avg(get(name)),7) for name in ('ref','now','first','adj1')),
              round(avg(get('ref')<0),5),len(rows))
for key in ('version','revision'):
    print(key)
    for name in ('now','first','adj1','later','adjacent'):
        values=[]
        for run in runs:
            rows=run['rows']
            wt=np.array([r['j'] for r in rows])
            u,v=get(name),get('ref')
            pos=v>0
            values.append([avg(u),abs(avg(u-v)),avg(np.sign(u)==np.sign(v)),avg(v<0),
                           np.average(u[pos]>0,weights=wt[pos]),np.average(u[~pos]<0,weights=wt[~pos])])
        print(name,np.round(np.mean(values,0),7))
