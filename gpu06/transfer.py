"""Frozen replay only. No selection, breeding or holdout access."""
import sys
sys.dont_write_bytecode=True
from lineage import read,data,Path,np,json,save
from dissect import OUT,EVENTS,stats
from bench import cp,run,rng
SEED=602107
R=8

def controls(w):
    x,y=w.astype(float).transpose(2,0,1)
    b=.2*x
    r=y-b
    lag=np.roll(r,1,axis=1)
    lag[:,0]=0
    z=lag*(1+x*np.roll(x,1,axis=1))
    # fit scalar on strictly previous observations, no access to rho
    def past(m): return m.cumsum(1)-m
    c=past(z*r)/(1+past(z*z))
    guesses=[0,b,b+.10818181818181818*np.roll(y,1,axis=1)*(np.arange(y.shape[1])>0),
             b+.14875*lag,b+.14875*z,b+c*z]
    return np.stack([np.mean((p-y)**2,1) for p in guesses],1)

def main(folder,first=False):
    rows=[]
    for phase,strata in json.loads((OUT/'dissection.json').read_text())['sample'].items():
        for j,s in enumerate(strata):
            for island,(t,i) in enumerate(s):
                if t:
                    assert i//512==island
                    rows.append([t,i,j,island])
    if first:
        rows=[]
        for t in (26,99,499,998):
            a=read(folder,t)
            h=(a['dna'][:,:24]>>6)&15
            m=(h==8).any(1).astype(int)+2*(h==9).any(1)
            m=m.reshape(128,512)
            for j in (1,2):
                valid=(m==j)&(np.tile(m[:,:128],4)==0)
                keys=rng(SEED,31,t,j).random(m.shape)
                for k in np.where(valid.any(1))[0]:
                    i=np.argmax(keys[k]*valid[k])
                    rows.append([t,int(i+512*k),4+j,int(k)])
    rows.sort()
    pop=[]
    for row in rows:
        t,i,j,k=row
        a=read(folder,t)[k*512:(k+1)*512]
        p=i%128
        assert a['parent'][p]==a['parent'][i%512]
        assert np.array_equal(read(folder,t-1)['dna'][a['parent'][p]],a['dna'][p])
        pop.append(a['dna'].copy())
        row.extend((stats(a)[[p,i%512],2:4]@[1,2]).astype(int).tolist())
    pop=np.stack(pop)
    out=[]
    for h in range(0,len(rows),128):
        block=rows[h:h+128]
        n=len(block)
        idx=np.arange(n)[:,None]
        kid=np.array([r[1]%512 for r in block])
        pair=np.stack([kid%128,kid],1)
        g=cp.asarray(pop[h:h+n].reshape(-1,32))
        gp=cp.asarray(pop[h:h+n][idx,pair].reshape(-1,32))
        tests=[]
        for rep in range(R):
            losses=[]
            for j,rho in enumerate((.2,.8)):
                key=2*rep+j
                old=data(n,1024,rho,SEED,h,key)
                other=data(n,1024,rho,SEED+1,h,key)
                new=old.copy()
                new[:,:,1]=.2*old[:,:,0]+.4*other.prod(2)+.4*old[:,:,1]
                a,b=[run('warp',g,cp.asarray(w))[1].get().reshape(n,512) for w in (old,new)]
                # shuffle the order of intact x,y pairs
                sh=rng(SEED,h,key).permuted(np.tile(np.arange(1024),(n,1)),axis=1)
                shuffled=np.take_along_axis(new,sh[:,:,None],axis=1)
                l=run('warp',gp,cp.asarray(shuffled))[1].get().reshape(n,2)
                losses.append((a,b,controls(new),l))
            old,new,ctrl,shuf=[(a+b)*.5 for a,b in zip(*losses)]
            tie=rng(SEED+2,h,rep).random(old.shape)
            parts=[]
            for loss in (old,new):
                assert np.isfinite(loss).all()
                rank=np.lexsort((tie,loss),axis=1).argsort(1)+1
                parts.extend([loss[idx,pair],rank[idx,pair],(rank[idx,pair]<=128).astype(int)])
            tests.append(np.column_stack(parts+[shuf,ctrl,1+(new[:,:,None]<ctrl[:,None,:]).sum(1)]))
        for row,test in zip(block,np.stack(tests,1)):
            out.append(row+test.mean(0).tolist()+[int(((test[:,1]>test[:,0])&(test[:,7]<test[:,6])).sum()),int(((test[:,1]<test[:,0])&(test[:,7]>test[:,6])).sum())])
        print(len(out),flush=True)
    np.savetxt(OUT/('first.csv' if first else 'transfer.csv'),out,delimiter=',',fmt='%.12g',comments='',header='t,i,event,island,parent_mask,child_mask,old_p,old_c,rank_p,rank_c,sel_p,sel_c,new_p,new_c,nrank_p,nrank_c,nsel_p,nsel_c,shuffle_p,shuffle_c,zero,x,y_memory,res_memory,fixed,online,r_zero,r_x,r_y,r_res,r_fixed,r_online,to_win,to_loss')

if __name__=='__main__': main(Path(sys.argv[1]),'--first' in sys.argv)
