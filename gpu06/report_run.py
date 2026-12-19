"""Audit archived ancestry, selection-only losses and submitted genome hashes."""
import sys
sys.dont_write_bytecode=True
from lineage import np,read,admission,Path,save,json
from handoff import DEST,encode,hashlib


def report(folder):
    entries=[]
    prev=None
    for t in range(1000):
        a=read(folder,t)
        assert len(a)==65536
        if t:
            assert np.array_equal(prev['root'][a['parent']],a['root'])
            assert (a['parent'].reshape(-1,512)[:,:128]==a['parent'].reshape(-1,512)[:,128:256]).all()
        hits=admission(folder,t,a,prev)
        entries.append([t,float(a['loss'].mean()),float(a['loss'].min()),len(np.unique(a['root'])),
                        len(hits),int((a['gain']>0).sum()),float(a['dna'][:,28].mean())])
        prev=a
    reps=json.loads((DEST/'representatives.json').read_text())
    objects=reps['representatives']
    assert [(r['generation'],r['group']) for r in objects]==[(t,k) for t in [0,999] for k in range(12)]
    blob=b''
    for r in objects:
        genome=read(folder,r['generation'])[r['id']]['dna']
        assert r['id']//512==r['group']
        assert all(r[k]==v for k,v in encode(genome).items())
        blob+=genome.astype('<u4').tobytes()
    assert len(blob)==3072 and hashlib.sha256(blob).hexdigest()==reps['sha256_concatenated']
    print('Development MSE:',*[np.mean([r['development_mse'] for r in objects if r['generation']==t]) for t in (0,999)])
    print('Root lock:',next((x[0] for x in entries if x[3]==128),None))
    print('Crossings:',sum(x[4] for x in entries[1:]))
    print(entries[0],entries[-1])
    save(DEST/'history.json',dict(columns=['generation','mean_mse','min_mse','roots','screen_crossings_or_founders','positive_screens','mean_length'],rows=entries))


if __name__=='__main__':
    report(Path(sys.argv[1]))
