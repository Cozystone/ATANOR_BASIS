"""Fixture tests only: fake rankings, tiny independent numerical checks, no selection by phenotype."""
import sys
sys.dont_write_bytecode=True
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
import lineage as L
import revert as R
import viewer as V
from bench import genomes,reference

if __name__=='__main__':
    # Test two independent batches, not the experimental configuration.
    dna=genomes(1024,seed=484)
    offspring,info=L.reproduce(dna,None,484,1,synthetic=True)
    assert np.all(info[:,0]//512==np.arange(1024)//512)
    seen=[0,0,0]
    for i,(parent,op) in enumerate(info):
        if np.array_equal(dna[parent],offspring[i]):
            continue
        back,again,_=R.reverse(dna[parent],offspring[i],op)
        assert np.array_equal(back,dna[parent]) and np.array_equal(again,offspring[i])
        seen[op]+=1
    print('Reversible edits:',seen)
    assert all(seen)
    # A short evaluation disconnected from any breeding or storage.
    l,s=L.measure(dna[:512],77,0,1,T=9,probe=7)
    ref=np.mean([reference(dna[:512],L.data(1,9,rho,77,0,j))[1] for j,rho in enumerate((.2,.8))],axis=0)
    assert np.max(abs(l-ref))<1e-5 and np.isfinite(s).all()
    print('GPU vs CPU:',np.max(abs(l-ref)))
    # Exercise actual file writes and restart with invented scores.
    def fixture(dna,seed,t,groups):
        return np.arange(len(dna),dtype='f'),np.full(len(dna),1 if t else -1,dtype='f')
    with TemporaryDirectory() as tmp,patch.object(L,'measure',fixture):
        root=Path(tmp)/'fake'
        L.evolve(root,1,3,23)
        copy=L.read(root,2).copy()
        L.frame(root,2).unlink()
        L.evolve(root,1,3,23,True)
        assert np.array_equal(copy,L.read(root,2))
        t,ids=next(R.crossing_batches(root))
        assert t==1
        idx=int(ids[0])
        assert len(list(L.ancestry(root,t,idx)))==2
        # Fixed small paired replay. The scores never return to a population.
        R0=R.paired
        with patch.object(R,'paired',lambda g,seed:R0(g,seed,4,16)) as fn:
            result=R.audit_one(root,t,idx,12)
            probe=result['evidence']
            assert probe['gain'][:2]==probe['gain'][2:]
            # Zero readout cannot use evidence, even when states change.
            blank=dna[:4].copy()
            blank[:,24:28]=0
            check=R.evidence(blank,112,8)
            assert max(abs(x) for x in check['gain'])<1e-6
            L.save(root/f"audit-12-{t}-{idx}.json",result)
        win=V.tk.Tk()
        win.withdraw()
        v=V.Viewer(win,root)
        v.first()
        assert v.t==t and v.focus==idx and len(v.mapping)==512
        v.parent()
        assert v.focus==L.read(root,t)[idx]['parent']
        win.destroy()
        print('Restart, chronology, viewer and parent: OK')
