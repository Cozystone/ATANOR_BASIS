"""seat maker for seat life, 12-30: the body, ready to be worn by the home (life_home/home3.py).  Five places in live(), and two numbers of the room to hand on (05:35); nothing else changes (08:32: and the one line w.pull in one_child.Being.look, see outing.py).  Env TABLE = share of the outings that go to the table (0: no body at all, nothing is loaded).
  1  in the thread that lives, before the life file is read      hands = home_body.Hands(I, SEED)
  2  after the life file was read                                hands.wake(z.get('body'))
  3  where an outing is chosen                                   k_ = hands.out(bag[-1]); k_ == bag[-1] and bag.pop()
  4  when it comes home (or is fetched)                          say = hands.back(place)      practises what it lived, 3 to 5 s; -> one line for the diary, or None
  5  in put(dict(...))                                           body=hands.keep()            1.7 MB; in the evening keep(True), 13 MB, holds the pictures it practises from too
  and  at every look, after w.sense():  el = getattr(w, 'took', 1.)  is how many seconds this look lasts: J.beat(..., el=torch.full((1, 1), el)), and an outing pays its debt in seconds;  getattr(w, 'unsure', None)  is true while the hands do not yet get where they mean to: step() then gives right = -1 (the flock's column 56) and nothing asked, so that no act is learnt from it
The table is an outing like the others: 64 looks, names said by the voices the exam never uses, the same belly, the same memory."""
import os, sys, random; HERE = os.path.dirname(os.path.abspath(__file__)); LETTER = '탁'
class Hands:
    def __init__(s, I, seed, share=None, **how):
        s.share = float(os.environ.get('TABLE', 0)) if share is None else share; s.on = s.share > 0; s.r = random.Random(seed)
        if s.on: sys.path.append(HERE); import body, outing; s.body = body; s.b = body.Body(1, seed, **how); outing.new_eye(s.b); s.e = outing.Ears(1); I.WORLDS[LETTER] = outing.outing(s.b, s.e); I.FLOOR[LETTER] = .5
    def wake(s, z): s.on and z and (s.b.back(z), 'ears' in z and s.e.back(z['ears']))
    def out(s, childhood): return LETTER if s.on and s.r.random() < s.share else childhood
    def back(s, place):
        if not (s.on and place.room == LETTER): return None
        s.b.learn(); c = {k: float(v.sum()) for k, v in place.count.items()}; return dict(reached=int(c['reached']), touched=int(c['touched']), landed=int(c['landed']), real=int(c['real']), called=int(c['asked']), right=int(c['right']), saw=int(c['found']), there=int(c['there']), changes_seen=int(s.b.nt[0]), sure=bool(s.b.ready[0]))
    def keep(s, pictures=False): return dict(s.b.keep(pictures), ears=s.e.keep()) if s.on else None
