"""all rooms for grown brains, as in the rearing log: python tmp/rooms.py ROOMS N DICE FILE.."""
import sys; A_=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as R; E,J=R.E,R.J
rooms,n,dice,files=A_[0],int(A_[1]),int(A_[2]),A_[3:]; OP=1901858568
with torch.no_grad():
    p=E.named(E.load(files)); a=R.lives(p,[(k,n) for k in rooms],OP,dice,True,floors=(.2,)); w=R.lives(p,[(k,n) for k in rooms],OP,dice,True,reset=True,floors=(.2,))
for m in range(len(files)):
    ok=[k for k in rooms if a[k][0][m]-w[k][0][m]>=.15]; print(files[m].split('_')[-2] if '_' in files[m] else m, len(ok), 'of', len(rooms), ' '.join(f'{k}{a[k][0][m]:.2f}' for k in rooms), '| short', ' '.join(k for k in rooms if k not in ok))
