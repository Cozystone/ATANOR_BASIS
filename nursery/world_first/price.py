"""pages priced in life itself: 48 lives in lived worlds, bodies changing as they do in rearing, nothing emptied.  Asked at every fresh movement: which of my recent movements was it?  And: does the foreseen change come nearer to what came?"""
if __name__=='__main__':
    import os; os.environ.update(OPENBLAS_NUM_THREADS='1'); import sys,torch,numpy as np,torch.nn.functional as F,bodies; from change import ChRecalling; D='D:/ATANOR-experiments/world-first/out/'; B=48; many=bodies.ManyBodies(B,bodies.lived(),99,8); L=[many.stretch(80) for _ in range(24)]; torch.cuda.set_per_process_memory_fraction(.4)
    for n in sys.argv[1:]:
        m=ChRecalling().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); m.eval(); torch.manual_seed(5); mem=m.start(B,'cuda'); h=m.fresh(B,'cuda'); was=None; C=[];Q=[];DD=[];GO=[]
        with torch.no_grad():
            FV=[]
            for e,a,d,w,five in L:
                e,a,d,w,five=[torch.from_numpy(z).cuda() for z in (e,a,d,w,five)]
                with torch.autocast('cuda',torch.bfloat16): v,s=[torch.cat(z) for z in zip(*[m.sense(e[k:k+20],a[k:k+20],e[k-1] if k else was) for k in range(0,80,20)])]; y,h=m.live(v,s,h,did=d); tr=m.lay(mem,y,v,d); q=torch.stack([m.coming(m.about(y,torch.full_like(w,k),tr)).float() for k in range(19)],2)
                dv=(v-torch.cat([mem['x'],v[:-1]])).float(); C.append(m.came(dv)); GO.append(dv.norm(dim=2)>.5); Q.append(q); DD.append(d); FV.append(five); mem=m.keep(tr); was=e[-1]
            C,GO,Q,DD,FV=[torch.cat(z) for z in (C,GO,Q,DD,FV)]; T=len(C); i=torch.arange(B,device='cuda')
            c=C[1:]; go=GO[1:]; d=DD[1:]; q=Q[:-1]; T-=1; qt=q.gather(2,d[...,None,None].expand(-1,-1,1,256))[:,:,0]; prev=DD[:-1]
            five=FV[1:]; true=(five==d[...,None]).long().argmax(2); cand=five; ok=(cand!=prev[...,None]); ok[...,0]=False; same=(FV[1:]==FV[:-1]).all(2); use=ok.gather(2,true[...,None])[...,0]&go&same; use[:300]=False
            age=torch.zeros(T,B,dtype=torch.long,device='cuda'); 
            for t in range(1,T): age[t]=torch.where(same[t],age[t-1]+1,0)
            def score(corr,g):
                z=F.normalize(q.gather(2,cand[...,None].expand(-1,-1,-1,256))+g*corr,dim=-1); s=torch.einsum('tbkz,tbz->tbk',z,c).masked_fill(~ok,-9); near=(F.normalize(qt+g*corr.gather(2,true[...,None,None].expand(-1,-1,1,256))[:,:,0],dim=-1)*c).sum(2)[300:][go[300:]].mean(); hit=(s.argmax(2)==true); late=use&(age>=150); return '%.3f, 20 s into the stay %.3f / %.3f'%(float(hit[use].float().mean()),float(hit[late].float().mean()),float(near))
            zero=torch.zeros(T,B,5,256,device='cuda'); out={'none':score(zero,0)}
            for name,r in (('pace .03',.03),('pace .1',.1)):
                p=torch.zeros(B,19,256,device='cuda'); co=torch.zeros(B,256,device='cuda'); p2=p.clone(); A=[];S=[]; K=torch.zeros(B,19,device='cuda')
                for t in range(T):
                    A.append(p[i[:,None],cand[t]]); S.append(p2[i[:,None],cand[t]]); er=(c[t]-qt[t])*go[t][:,None]; p[i,d[t]]+=r*(er-p[i,d[t]])*go[t][:,None]; e2=er-co-p2[i,d[t]]; co=co+r*e2*go[t][:,None]; p2[i,d[t]]+=r*e2*go[t][:,None]
                A,S=torch.stack(A),torch.stack(S)
                for g in (.5,1,2): out[f'{name}, x{g}']=score(A,g); out[f'{name}, common part apart, x{g}']=score(S,g)
            print(n,'(which was mine, blind %.3f / nearness to what came), %d questions, %d late'%(float((1/ok.sum(2).float())[use].mean()),int(use.sum()),int((use&(age>=150)).sum())),flush=True); [print('   ',k,x,flush=True) for k,x in out.items()]
    os._exit(0)
