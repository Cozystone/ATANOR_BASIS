"""How a grown brain lives in the workshop field (room +).   python tmp/craft.py T LIVES FILE..    env RESET=1: memory emptied at every look.  FEW=4 kinds in every life unless told; DEEP=share of deep lives; SHEET=die"""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=[os.environ.get('NETDIR','fast9'),'.']; sys.argv=['x','-']
import torch, anyroom as Y, roomE_craft as R
E,DEV=Y.E,Y.DEV; T,n,F=int(ARG[0]),int(ARG[1]),ARG[2:]; M=len(F); keep=[]; R.Wc.few=int(os.environ.get('FEW',4)); R.Wc.deep=float(os.environ.get('DEEP',.5))
for floor in (0.,.2):
    keep.clear(); alive=[]; part=[]
    def watch(t,ws,a):
        w=ws[0]
        if not keep: keep.append(w)
        if t+1 in (64,128,T): alive.append(w.alive.view(M,n).float().mean(1))
        if (t+1)%(T//4)==0: part.append((w.stat['tried'].view(M,n).sum(1).clone(),w.stat['opened'].view(M,n).sum(1).clone()))
    with torch.no_grad(): Y.lives(E.named(E.load(F)),[('+',n)],1901858568,int(os.environ.get('SHEET',777101)),True,floors=(floor,),T=T,watch=watch,reset=os.environ.get('RESET')=='1')
    S={k:v.view(M,n).sum(1) for k,v in keep[0].stat.items()}; P=[(part[0][0],part[0][1])]+[(b[0]-a[0],b[1]-a[1]) for a,b in zip(part,part[1:])]
    for m in range(M): print('starving' if not floor else 'kept fed',F[m].split('/')[-1][-18:-3],'| alive 64/128/%d'%T,' '.join('%.2f'%x[m] for x in alive),'| belly %.2f'%(S['store'][m]/n/T),'| opened a life %.2f (second kind %.2f)'%(S['opened'][m]/n,S['opened2'][m]/n),'| right key, by quarter of life',' '.join('%.2f'%(o[m]/t[m].clamp(min=1)) for t,o in P),'| made %.2f taken %.1f'%(S['made'][m]/n,S['taken'][m]/n),flush=True)
