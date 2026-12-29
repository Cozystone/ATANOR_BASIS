"""world6, finer; and controls: no way back (kappa 0), no learning of what it causes (G frozen at a random start), a mobile on every limb in turn for longer."""
from world5 import *
import world3
if __name__=='__main__':
    for e,free,eta,kappa in ((.04,0.,.03,0.),(.04,0.,.03,.01),(.04,0.,.03,.02),(.04,0.,.03,.03),(.04,0.,.01,.03),(.04,1e-5,.03,.03),(.08,0.,.03,.03),(.15,0.,.03,.03)):
        for eps in ((.01,) if kappa!=.03 or free or e!=.04 or eta!=.03 else (.003,.01,.03)): world3.story(dict(e=e,eps=eps,free=free,kappa=kappa,eta=eta),B=256,cls=Cause,T=2700,seed=1)
