"""world5 with a gentler answer from the world, a longer time, and a shared budget (e) that lets one limb win."""
from world5 import *
import world3
if __name__=='__main__':
    for e,free,eta,kappa in ((.04,0.,.03,.03),(.04,0.,.03,.06),(.04,0.,.03,.1),(.04,0.,.1,.03),(.04,0.,.1,.06),(.04,0.,.01,.06),(.04,3e-5,.03,.06),(.015,0.,.03,.03),(.015,0.,.03,.06),(.015,0.,.03,.1),(.015,3e-5,.03,.06),(.015,0.,.1,.06),(.005,0.,.03,.06),(.005,0.,.1,.06)):
        world3.story(dict(e=e,eps=.01,free=free,kappa=kappa,eta=eta),B=192,cls=Cause,T=2700)
