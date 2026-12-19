"""Read archived frames only. Price identity, matched siblings and stratified samples."""
import sys
sys.dont_write_bytecode=True
from lineage import read, np, Path, save
OUT=Path(__file__).resolve().parent/'handoff'
PHASES=[0,27,100,500,999]
LABELS=['length','both','x','y','xy_strength','one']
EVENTS=['lost_x','lost_y','gain_both','lost_last','del_other','split','readout','loss_both_del','loss_both_change']
STAT=['n','better','equal','selected','control_selected','improvement_sum','abs_sum']


def stats(a):
    v=a['dna'][:,:24]
    h=v>>6&15
    x=(h==8).any(1)
    y=(h==9).any(1)
    L=a['dna'][:,28]
    return np.column_stack([L,x&y,x,y,((v>>11)*((h==8)|(h==9))).sum(1)/32768,L==1])


def main(folder):
    rng=np.random.default_rng(4206)
    n=65536
    ids=np.arange(n)
    cidx=ids//512*512+ids%128
    arr=read(folder,0)
    z=stats(arr)
    out=dict(measures=LABELS,events=EVENTS,fields=STAT,phases=[],snapshots={})
    samples={}
    for begin,end in zip(PHASES,PHASES[1:]):
        start=z.mean(0)
        sel=np.zeros((128,len(LABELS)))
        mut=sel.copy()
        agg=np.zeros((len(EVENTS),128,len(STAT)))
        # One random observed edit per island and event in this phase, minimum random key.
        keys=np.full((len(EVENTS),128),np.inf)
        chosen=np.zeros((len(EVENTS),128,2),int)
        for t in range(begin,end):
            b=read(folder,t+1)
            u=stats(b)
            p=b['parent']
            assert (p.reshape(-1,4,128)==p.reshape(-1,4,128)[:,:1]).all()
            assert np.array_equal(arr['dna'][p[::512]],b['dna'][::512])
            selected=z[p]
            sel+=(selected-z).reshape(128,512,-1).mean(1)
            mut+=(u-selected).reshape(128,512,-1).mean(1)
            if t in (0,1,5,10,27,50,100,200,300,400,500,600,700,800,900,998):
                out['snapshots'][t]=[z.mean(0).tolist(),selected.mean(0).tolist()]
            if t<998:
                survives=np.zeros(n,bool)
                survives[read(folder,t+2)['parent']]=True
                win=b['loss'][cidx].astype(float)-b['loss']
                loss=selected[:,1]>u[:,1]
                delete=(b['edit']==2)&(u[:,0]<selected[:,0])
                split=u[:,0]>selected[:,0]
                changes=[loss&(u[:,2]==0),loss&(u[:,3]==0),u[:,1]>selected[:,1],
                         (selected[:,2:4].sum(1)==1)&(u[:,2:4].sum(1)==0),
                         delete&(selected[:,2]==u[:,2])&(selected[:,3]==u[:,3]),split,
                         (b['dna'][:,24:28]!=b['dna'][cidx,24:28]).any(1),
                         loss&delete,loss&(b['edit']==0)]
                for j,event in enumerate(changes):
                    ind=np.flatnonzero(event)
                    if not len(ind): continue
                    pop=ind//512
                    d=win[ind]
                    for k,values in enumerate([None,d>0,d==0,survives[ind],survives[cidx[ind]],d,abs(d)]):
                        agg[j,:,k]+=np.bincount(pop,weights=values,minlength=128)
                    if j in (0,1,2,3,4):
                        vals=rng.random(len(ind))
                        ix=np.flatnonzero(vals<keys[j,pop])
                        if len(ix):
                            ix=ix[np.argsort(vals[ix])[::-1]]
                            # Explicit minimum per island even for repeated indices.
                            np.minimum.at(keys[j],pop[ix],vals[ix])
                            take=ix[vals[ix]==keys[j,pop[ix]]]
                            chosen[j,pop[take],0]=t+1
                            chosen[j,pop[take],1]=ind[take]
            arr,z=b,u
        assert np.allclose(start+(sel+mut).mean(0),z.mean(0))
        print(begin,end,'start',start,'selection',sel.mean(0),'transmission',mut.mean(0),'final',z.mean(0),flush=True)
        out['phases'].append(dict(start=begin,end=end,initial=start.tolist(),final=z.mean(0).tolist(),
            selection=sel.mean(0).tolist(),transmission=mut.mean(0).tolist(),
            islands_negative=(sel<0).sum(0).tolist(),events=agg.sum(1).tolist(),
            paired_islands=np.sign(agg[:,:,3]-agg[:,:,4]).sum(1).tolist()))
        samples[begin]=chosen[:5].tolist()
    out['sample']=samples
    save(OUT/'dissection.json',out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
