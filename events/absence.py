"""One provisional negative impulse per expectation, plus late correction."""
from dataclasses import dataclass
from math import log1p, isfinite


@dataclass(slots=True)
class Expectation:
    p: float
    deadline: float
    fired: bool = False
    closed: bool = False

    @classmethod
    def schedule(cls, now, p, u, delay_quantile):
        """Supply independent uniform u, and a conditional arrival quantile."""
        if not (0 < p < 1 and 0 < u < 1 and isfinite(now)):
            raise ValueError("nondegenerate probabilities and finite time required")
        q = u / (1-p+p*u)
        wait = delay_quantile(q)
        if not (wait >= 0 and isfinite(now+wait)):
            raise ValueError("invalid or unrepresentable arrival time")
        return cls(p, now+wait)

    def wake(self, now):
        """Called by a timer queue, including during external silence."""
        if self.closed or self.fired or now < self.deadline:
            return 0.
        self.fired = True
        return -self.p

    def arrive(self):
        """An actual matched observation cancels an outstanding timer."""
        if self.closed:
            return 0.
        self.closed = True
        return 1. if self.fired else 1.-self.p


def check():
    import heapq
    from math import exp
    # Mechanics only. No synthetic gate score, no fitted parameters.
    qfun = lambda q: -log1p(-q)
    worst = 0.
    N = 4096
    for p in (.05,.5,.9,.99):
        for t in (.01,.1,1.,2.,4.,8.,12.):
            pending = []
            for i in range(N):
                timer = Expectation.schedule(0.,p,(i+.5)/N,qfun)
                heapq.heappush(pending,(timer.deadline,i,timer))
            fired = []
            while pending and pending[0][0] <= t:
                alarm,_,timer = heapq.heappop(pending)
                change = timer.wake(alarm)
                assert change == -p and timer.wake(alarm)==0
                fired.append(timer)
            delta = -p*len(fired)/N
            exact = p*exp(-t)/(1-p+p*exp(-t))-p
            worst = max(worst,abs(delta-exact))
            assert abs(delta-exact) <= p/(2*N)+1.e-12
            for timer in fired:
                assert abs(-p+timer.arrive()-(1-p))<1.e-14
                assert timer.arrive()==0
            for alarm,_,timer in pending:
                assert timer.arrive()==1.-p and timer.wake(alarm)==0
    print("28 midpoint checks, maximum absolute error",worst)
    print("early/late correction and duplicate suppression passed")


if __name__ == "__main__":
    check()
