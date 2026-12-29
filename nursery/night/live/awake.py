"""(12-30, night/live/awake.py) The waking half of night/live/days.py: as bench/awake.py, but WITHOUT the sixteen notebooks (forbidden since 12-28): the memory of the day is the brain's own overlaid sheets and nothing else.   python bench/awake.py BRAIN.pt STATE.pt OUT.pt DAY NUMBER DICE FULL    STATE missing: a life begins"""
import os, sys, time; ARG=sys.argv[1:]; os.environ.setdefault('CPU','1'); os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.path[:0]=['fast9','.','gates','body']; sys.argv=['x','-']
import torch; torch.set_num_threads(1)
import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
CHILD='yIL892ADGHKNPRJm'; OP=1901858568; DEV=I.DEV; A=I.A
@torch.no_grad()
def live(brain,state,DAY,d,DICE,FULL):
    p={k:v[None].float() for k,v in brain.items()}; g=torch.Generator(device=DEV).manual_seed(DICE*1000+d); torch.manual_seed(DICE*1000+d); nf,nc=DAY//4//256,DAY//2//64; plan=[('@',256)]*nf+[('+',256)]*nf+[(CHILD[(j+d)%16],64) for j in range(nc)]; plan=[plan[k] for k in torch.randperm(len(plan),generator=torch.Generator().manual_seed(DICE*100+d)).tolist()]
    st,store,felt=state if state else (J.fresh(1,1,opts=OP),torch.full((1,),.5),torch.zeros(1,17)); rec={64:[],256:[]}; line=[]; ate={'@':[],'+':[]}; V=lambda x:x[None].float(); fed=0
    for k,T in plan:
        w=I.WORLDS[k](1,g,False); w.floor=.2; w.harm=1.; w.room=k; w.wide=1; w.store=store.clone(); Z=[]; b=0.; code=ord(k)
        for t in range(T):
            if FULL: w.store=torch.ones_like(w.store)
            w.sense(); z8=torch.zeros(1,8); snd=w.sound.float() if torch.is_tensor(w.sound) else z8; lamp=w.lamp.float() if torch.is_tensor(w.lamp) else z8[:,0]; look=w.look.float()
            lg,_,_,st=J.beat(p,V(look),V(w.store),V(lamp),V(snd),V(felt),st,OP); a=torch.multinomial(lg.reshape(1,A).softmax(1),1,generator=g)[:,0]; X=torch.cat([look.flatten(1),snd,w.store[:,None],lamp[:,None],felt],1); al=w.alive.float(); r,e,ok,pr,_=w.step(a); s=w.savour if hasattr(w,'savour') else r; felt=J.felt_of(look,e,a,s,al); Z.append((X,a.to(torch.uint8),r,s)); line.append((X[0],a[0].to(torch.uint8),r[0],s[0],lg.reshape(1,A).log_softmax(1)[0,a[0]],torch.tensor(code))); b+=float(w.store); fed+=float(w.store)<=.2001
        store=w.store.clone(); rec[T].append([torch.stack(q,1) for q in zip(*Z)]); 
        if k in ate: ate[k].append(b/T)
    live.line=[torch.stack(q) for q in zip(*line)]      # the day in the order it was lived, with how sure each act was then (12-27)
    return (st,store,felt),{T:[torch.stack(q,2) for q in zip(*v)] for T,v in rec.items()},{k:sum(v)/max(1,len(v)) for k,v in ate.items()},fed/DAY
if __name__=='__main__':
    B,S,O,DAY,d,DICE,FULL=ARG[0],ARG[1],ARG[2],int(ARG[3]),int(ARG[4]),int(ARG[5]),ARG[6]=='1'; t=time.time(); st=torch.load(S,weights_only=False) if os.path.exists(S) else None
    st,rec,ate,fed=live(torch.load(B,weights_only=True,map_location='cpu'),st,DAY,d,DICE,FULL); torch.save(dict(state=st,rec=rec,ate=ate,fed=fed,line=live.line),O+'.part'); os.replace(O+'.part',O); print('%.1f ms a look'%((time.time()-t)/DAY*1000),ate,'fed by the parent %.2f of the day'%fed)
