from transfer import controls,data,np
a=[]
for j,rho in enumerate((.2,.8)):
    w=data(1024,1024,rho,602107,9001,j)
    u=data(1024,1024,rho,602108,9001,j)
    w[:,:,1]=.2*w[:,:,0]+.4*u.prod(2)+.4*w[:,:,1]
    a.append(controls(w))
s=np.mean(a,0)
print('means',s.mean(0),'better than previous',(np.diff(s,axis=1)<0).sum(0),'first',np.bincount(s.argmin(1),minlength=6))
