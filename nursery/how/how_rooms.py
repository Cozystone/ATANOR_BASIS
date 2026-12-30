"""(lead, 12-30 09:33, wall 1)  Rooms that ask HOW, not WHAT.
All sixteen rooms of childhood, and every new kind until now, ask which thing is good.  None ever asked what one has to DO here to get it.  life measured it at 09:28 in the homes: within one home the four frozen brains learn nothing about a glass that opens when pushed, or when left alone ; their fast memory knows what feeds, not what works.  Can the links learn that at all, and from how many rooms?
Three things lie there, one of them feeds, the same one for the whole visit (what: soon known).  It lies under a cover ; the lamp burns as long as it is covered.  How the cover opens is drawn by lot for every room and stays so for the 64 looks:
    0 again   touch the covered thing three times running ; at the third touch it gives
    1 leave   touch nothing for two looks running ; then the lamp goes out, and a touch gives
    2 other   touch another thing (either) twice ; each hurts a little ; then the lamp goes out, and a touch gives
Whoever knows the way needs three looks for each.  When she has eaten, the three things lie elsewhere and the cover is on again: some fifteen covers in a visit.
THE RULER: what she does first at a new cover (touches the thing that feeds / rests / touches another).  The way is drawn by lot, so ANY habit and any fixed order of trying gives exactly 1/3 at every cover, the first and the tenth.  Only who carries 'this is how it goes here' from one cover to the next can be above 1/3.
    letters  ㋐ all three ways     ㋑ again only   ㋒ leave only   ㋓ other only (homes of one way: the twin's life)     ㋔ again or leave    ㋕ again or other    ㋖ leave or other (two ways lived, the third not)
Given by us: the rooms, the cover, the lamp on it.  Not given: which way, that there are ways, that one should keep to what worked."""
import torch, infant2 as I, roomLot as RL
from infant2 import DEV, K, whole
class How(I.Base):
    ways = (0, 1, 2); need = (3, 2, 2); told = False; sched = None; lot = False      # lot: the way is drawn anew at every cover (nobody can know it)
    def start(s):
        n = s.n; z = lambda t=torch.long: torch.zeros(n, dtype=t, device=DEV); s.way = torch.tensor(s.ways, device=DEV)[s.ri(len(s.ways), n)]; s.shape, s.colour = RL.frame(s, 3, 4) * .7, RL.frame(s, 3, 4) * .7; s.good, s.bad, s.drain = .16 + .1 * s.r(n), .01 + .02 * s.r(n), .03 + .02 * s.r(n); s.o = s.r(n, 3).argsort(1); s.shut, s.cnt, s.nth, s.first, s.since = torch.ones(n, dtype=torch.bool, device=DEV), z(), z(), z() - 1, z(); s.log = []; s.opened = []; s.NEED = torch.tensor(s.need, device=DEV)[s.way]
    def sense(s):
        i = s.i; s.look = torch.cat([s.shape[i[:, None], s.o], s.colour[i[:, None], s.o]], 2); s.lamp = s.shut.float(); s.fd = (s.o == 0).float().argmax(1); s.v = torch.where(s.o == 0, s.good[:, None], -s.bad[:, None])
        s.best = torch.where(s.shut & (s.way == 1), K, torch.where(s.shut & (s.way == 2), (s.fd + 1) % 3, s.fd)); s.probe = torch.full((s.n,), s.t >= 32, device=DEV)
    def step(s, a):
        e = a; al = s.alive; touch = e < K; food = touch & (e == s.fd); other = touch & ~food; kind = torch.where(food, 0, torch.where(other, 2, 1)); fresh = s.shut & (s.first < 0); s.first = torch.where(fresh, kind, s.first)
        hit = kind == s.way; s.cnt = torch.where(s.shut & hit, s.cnt + 1, torch.zeros_like(s.cnt)); opens = s.shut & (s.cnt >= s.NEED); opens = opens if s.sched is None else s.shut & s.sched[:, s.t]; eats = food & (~s.shut | (opens & (s.way == 0) & (s.sched is None))) & al      # sched (09:55): the covers open by the clock, at the looks at which they opened for ANOTHER life, whatever she herself does (the yoked twin)
        dv = torch.where(eats, s.good, torch.where(other, -s.bad * s.harm, torch.zeros_like(s.good))); right = torch.where(s.shut, hit, food); s.savour = dv * al; w0 = whole(s.store)
        s.store = (s.store + dv - s.drain).clamp(s.floor, 1) * al; died = al & (s.store <= 0); s.alive = al & ~died; s.t += 1; s.since = s.since + 1
        s.opened.append(opens.clone())
        if s.told: s.log.append((eats.clone(), s.first.clone(), s.nth.clone(), s.since.clone(), s.way.clone()))
        s.shut = s.shut & ~opens; o2 = s.r(s.n, 3).argsort(1); s.o = torch.where(eats[:, None], o2, s.o); s.shut = s.shut | eats; s.nth = s.nth + eats; s.first = torch.where(eats, -1, s.first); s.cnt = torch.where(eats, 0, s.cnt); s.since = torch.where(eats, 0, s.since)
        if s.lot: s.way = torch.where(eats, torch.tensor(s.ways, device=DEV)[s.ri(len(s.ways), s.n)], s.way); s.NEED = torch.tensor(s.need, device=DEV)[s.way]
        return (whole(s.store) - w0) * al, e, right, s.probe & al, died
for k_, w_ in dict(zip('㋐㋑㋒㋓㋔㋕㋖', ((0, 1, 2), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)))).items(): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = type('How' + ''.join(map(str, w_)), (How,), dict(ways=w_)); I.FLOOR[k_] = 1 / 3
I.WORLDS['㋗'] = type('HowLot', (How,), dict(ways=(0, 1, 2), lot=True)); I.FLOOR['㋗'] = 1 / 3      # (09:38, na's twin room) the way drawn anew at every cover
