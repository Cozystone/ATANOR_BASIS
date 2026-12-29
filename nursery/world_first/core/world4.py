"""As world3: is it the evening-out of all directions (free) that keeps the other limbs going and the found one from winning?  Then with little or none of it the loop through the world should win outright."""
from world3 import *
if __name__=='__main__':
    for e in (.04,.015):
        for free in (0.,3e-5,1e-4):
            for eps in (.003,.01,.03):
                for eta in (.003,.01): story(dict(e=e,eps=eps,free=free,eta=eta),B=256)
