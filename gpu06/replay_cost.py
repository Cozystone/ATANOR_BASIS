"""Replay recorded edits only, on new unsealed 05 streams. No offspring generation."""
import sys
sys.dont_write_bytecode=True
from lineage import read,data,Path,np,json,save
from dissect import OUT,EVENTS
from bench import cp,ROOT,kernels,run


def main(folder):
    d=json.loads((OUT/'dissection.json').read_text())
    pairs=[]
    labels=[]
    for phase,strata in d['sample'].items():
        for j,picks in enumerate(strata):
            for group,(t,i) in enumerate(picks):
                if t:
                    a=read(folder,t)
                    p=i//512*512+i%128
                    assert a['parent'][i]==a['parent'][p]
                    pairs.append(a['dna'][[p,i]])
                    labels.append((int(phase),j,group))
    g=cp.asarray(np.stack(pairs).reshape(-1,32))
    code=(ROOT/'core.cu').read_text()
    line='err+=(y-xy.y)*(y-xy.y);'
    assert code.count(line)==1
    power=cp.RawKernel(code.replace(line,'err+=y*y;'),'warp')
    original=kernels['warp']
    loss=[]
    energy=[]
    for k in range(32):
        w=cp.asarray(data(1,1024,(.2,.8)[k%2],20261224,17,k))
        kernels['warp']=original
        q,l=run('warp',g,w)
        kernels['warp']=power
        q2,e=run('warp',g,w)
        assert bool(cp.all(q==q2))
        loss.append(l.get().reshape(-1,2).astype(float))
        energy.append(e.get().reshape(-1,2).astype(float))
    l=np.mean(loss,0)
    e=np.mean(energy,0)
    tab=np.column_stack([labels,l[:,1]-l[:,0],e[:,1]-e[:,0]])
    report=[]
    for phase in d['sample']:
        for j in range(5):
            part=tab[(tab[:,0]==int(phase))&(tab[:,1]==j)]
            dl,de=part[:,3:].mean(0)
            report.append([int(phase),EVENTS[j],len(part),dl,de,dl-de,int((part[:,3]<0).sum())])
            print(phase,EVENTS[j],len(part),'dMSE, dPower, remainder, better',*(round(x,7) for x in (dl,de,dl-de,(part[:,3]<0).mean())))
    save(OUT/'replay_cost.json',dict(seed=20261224,columns=['phase','event','n','child_minus_control','power_diff','minus_2_cross_diff','better'],summary=report,columns_raw=['phase','event_index','island','loss_diff','power_diff'],raw=tab.tolist()))


if __name__=='__main__':
    main(Path(sys.argv[1]))
