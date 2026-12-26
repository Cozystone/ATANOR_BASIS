"""How a grown brain lives in the field (room @), one life of T looks a map, weights frozen.   python tmp/field.py T LIVES FILE..    env RESET=1: memory emptied at every look"""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, roomE_field as R
E,DEV=Y.E,Y.DEV; T,n,F=int(ARG[0]),int(ARG[1]),ARG[2:]; M=len(F); keep=[]
def watch(t,ws,a):
    if not keep: keep.append(ws[0])
    if t+1 in (64,128,T): alive.append(ws[0].alive.view(M,n).float().mean(1))
for floor in (0.,.2):
    keep.clear(); alive=[]
    with torch.no_grad(): Y.lives(E.named(E.load(F)),[('@',n)],1901858568,777001,True,floors=(floor,),T=T,watch=watch,reset=os.environ.get('RESET')=='1')
    S={k:v.view(M,n).sum(1) for k,v in keep[0].stat.items()}; q=lambda a,b:(S[a]/S[b].clamp(min=1)).tolist()
    for m in range(M): print('starving' if not floor else 'kept fed',F[m].split('/')[-1][-18:-3],'| alive 64/128/%d'%T,' '.join('%.2f'%x[m] for x in alive),'| belly %.2f'%(S['store'][m]/n/T),'| cells %.0f'%(S['cells'][m]/n),'| goes when full %.2f low %.2f'%(q('full_go','full')[m],q('low_go','low')[m]),'| full looks a life %.0f'%(S['full'][m]/n),'| took food in view %.2f'%q('took','food')[m],'| new over old: picks %.2f chance %.2f'%((S['cross_new']/(S['cross_new']*0+keep[0].stat['cross'].view(M,n).sum(1).clamp(min=1)))[m],1.)+'| left or right, one of them new: takes the new %.3f of %d'%(q('side_new','side')[m],int(S['side'][m])),flush=True)
