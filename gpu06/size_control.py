"""Length-only null and sensitivity to tag depletion. No simulated genomes."""
import sys
sys.dont_write_bytecode=True
from lineage import read,np,save,Path
from dissect import OUT

def main(folder):
    res={}
    for t in [0,10,27,100,250,500,750,900,999]:
        g=read(folder,t)['dna']
        L=g[:,28].astype(float)
        tags=(g[:,:24]>>6)&15
        x=(tags==8)
        y=(tags==9)
        both=x.any(1)&y.any(1)
        px,py=x.sum()/L.sum(),y.sum()/L.sum()
        def expected(p,q):
            return (1-(1-p)**L-(1-q)**L+(1-p-q)**L).mean()
        means=[float(a) for a in (L.mean(),both.mean(),expected(1/11,1/11),
                                    expected(px,py),px,py,((g[:,:24]>>11)==1).sum()/L.sum())]
        print(t,*[round(x,5) for x in means])
        res[t]=means
    save(OUT/'size_control.json',dict(columns=['length','both','uniform_given_length',
        'empirical_given_length','x_per_line','y_per_line','min_strength_per_line'],rows=res))

if __name__=='__main__':
    main(Path(sys.argv[1]))
