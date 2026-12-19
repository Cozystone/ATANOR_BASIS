"""Exact copy constraints and population-level decomposition on saved generations."""
import sys
sys.dont_write_bytecode=True
from lineage import read, np, Path, save
from dissect import OUT,PHASES


def main(folder):
    a=read(folder,0)
    phases=[]
    def group(x):
        return x.reshape(128,512).sum(1)
    def both(g):
        h=(g[:,:24]>>6)&15
        return (h==8).any(1)&(h==9).any(1)
    z=both(a['dna'])
    for begin,end in zip(PHASES,PHASES[1:]):
        total=np.zeros((128,13),dtype=np.int64)
        for t in range(begin+1,end+1):
            b=read(folder,t)
            # first quarter of every population are unmodified copies in parent order
            g=b['dna']
            u=both(g)
            L=g[:,28]
            z0=np.tile(u.reshape(128,512)[:,:128],(1,4)).ravel()
            l0=np.tile(L.reshape(128,512)[:,:128],(1,4)).ravel()
            dup=b['edit']==1
            delete=b['edit']==2
            loss=z0&~u
            total+=np.stack([group(z0)-group(z),group(u)-group(z0),
                group(dup),group(dup&(l0==24)),group(dup&(l0<24)&(L==l0)),
                group(delete),group(delete&(l0==1)),group(loss),group(loss&delete),
                group(~z0&u),group(u),group(L==1),group(dup&(L>l0))],1)
            z=u
        print(begin,total.sum(0),flush=True)
        phases.append(total.tolist())
    a=np.sum(phases,0)
    print('total',a.sum(0),'positive',(a[:,:2]>0).sum(0),'median',np.median(a[:,:2],0))
    save(OUT/'census.json',dict(boundaries=PHASES,per_phase_per_group=phases,
        columns=['selected_minus_current','child_minus_selected','split_attempt','full_block','strength_one_block',
                 'deletion_attempt','last_block','lost_both_status','via_deletion','gained_both_status',
                 'both_exposure','one_line_exposure','actual_splits']))


if __name__=='__main__':
    main(Path(sys.argv[1]))
