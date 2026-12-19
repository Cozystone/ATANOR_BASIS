import json, numpy as np
from numba import njit
from worlds import World, first_contacts
@njit
def test(X,Y,R):
 n,m=R.shape
 C=np.zeros((n,n)); W=np.zeros((2,n,m)); ex=np.zeros(n); ep=np.zeros(m)
 a=np.zeros((3,n)); v=np.zeros(m); E=np.zeros((4,len(X)))
 for t in range(len(X)):
  x=X[t]; l=C@x
  phi=np.tanh(2*(l@R)/np.sqrt(1e-6+l@l))
  H=np.empty((3,n));H[0]=l
  for k in range(2):H[k+1]=l+W[k]@phi
  pred=np.array([a[i]@H[i] for i in range(3)])
  raw=v@phi
  y=Y[t]
  for k in range(3):
   err=y-pred[k];E[k,t]=err**2
   a[k]+=.7*err*H[k]/(.01+H[k]@H[k])
  E[3,t]=(y-raw)**2; v+=.7*(y-raw)*phi/(.01+phi@phi)
  rate=.1/(1+t/8000)/(.01+phi@phi)
  for i in range(n):
   f=n*y*ex[i]
   ff=rate*(f-H[1,i]); b=rate*(.5*f-H[2,i]); rev=rate*.5*n*y*x[i]
   for j in range(m):
    W[0,i,j]+=ff*phi[j]
    W[1,i,j]+=b*phi[j]+rev*ep[j]
  C+=(n*y*.5*(np.outer(x,ex)+np.outer(ex,x))-C)/(t+1000)
  ex=.9*ex+.1*y*x;ep=.9*ep+.1*y*phi
 return E
results=[]
for seed in range(84001,84007):
 life=World('features',seed).life()
 E=test(life['X'],life['Y'],np.random.default_rng(seed).normal(size=(32,256)))
 losses=np.array([first_contacts(e,life) for e in E])
 scores=losses.reshape(4,5,-1).mean(2)
 print(seed,scores[:,-1],flush=True)
 results.append(dict(seed=seed,scores=scores.tolist(),loss=losses.tolist()))
print(np.mean([r['scores'] for r in results],0))
with open('reproduction.json','w') as f:json.dump(results,f)
