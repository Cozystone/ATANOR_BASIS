"""Per-channel online synapse. Receipts include their origin timestamp."""
import heapq
import math
from bisect import bisect_left


class Synapse:
    def __init__(self, tau=512.):
        self.tau = tau
        self.start = self.yes = self.no = self.arrived = 0.
        self.time = 0
        self.hist = {}
        self.queue = []
        self.pending = {}
        self.count = self.pulses = self.reversed = 0

    def advance(self, t):
        assert t >= self.time
        # Lazy common discount. Histogram entries have their own timestamps.
        decay = math.exp((self.time-t)/self.tau)
        self.start *= decay
        self.yes *= decay
        self.no *= decay
        self.arrived *= decay
        self.time = t
        while self.queue and self.queue[0][0] <= t:
            _, origin = heapq.heappop(self.queue)
            if origin in self.pending:
                self.pending.pop(origin)
                self.no += math.exp((origin-t)/self.tau)
                self.pulses += 1

    def receive(self, origin):
        d = self.time-origin
        assert d > 0
        w = math.exp(-d/self.tau)
        if origin in self.pending:
            self.pending.pop(origin)
        else:
            # Exactly reverse this tag's decayed negative mass.
            self.no = max(0., self.no-w)
            self.reversed += 1
        self.yes += w
        self.arrived += 1.
        self.count += 1
        a,last = self.hist.get(d,(0.,self.time))
        self.hist[d] = (a*math.exp((last-self.time)/self.tau)+1.,self.time)

    def issue(self, u):
        # Two positive and two negative pseudocounts. Timing prior fades.
        p = (2+self.yes)/(4+self.yes+self.no)
        raw = (2+self.yes)/(4+self.start)
        self.start += 1.
        self.pending[self.time] = True
        target = u/(1-p+p*u)*(self.arrived+2)
        cum = 0.
        c16 = c64 = 0.
        alarm = None
        # Uniform two-point prior with total mass two, no true delay bounds.
        for d in sorted(self.hist.keys() | {4,128}):
            a,last = self.hist.get(d,(0.,self.time))
            cum += a*math.exp((last-self.time)/self.tau)+(d in (4,128))
            if d <= 16:
                c16 = cum
            if d <= 64:
                c64 = cum
            if alarm is None and cum>=target:
                alarm = d
        heapq.heappush(self.queue,(self.time+alarm,self.time))
        # Compare empirical time distribution, alarm-free and calendar estimators.
        age_mass = -math.expm1(-self.time/self.tau)/(-math.expm1(-1/self.tau))
        corrected = (2+self.arrived)/(4+age_mass)
        return p,raw,min(.999999,corrected),c16/(2+self.arrived),c64/(2+self.arrived),alarm
