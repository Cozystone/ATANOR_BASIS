## name
The one shaft (a moment is a sound)

## law
64 cells x: cells 1-4 are the ears, 5-10 the six limbs, 11-64 lie inside. W = the wires, 64 x 64.
Birth: x = 0; W = a random turning, with the six limb rows set to 0.
Every tick (.132 s):
1  p = W x                       p1..4 = the sound it expects; p5..10 = the movement it expects of its own limbs
2  a = cap(10 p5..10) + .35 chance      the limbs do what is foretold of them; cap = never more than 1.5 strong, all six together
3  s = world(a)
4  if |s| < .5: nothing has happened, x and W stay        <- the only when-then line
5  else y = (s, .1 a) and, for each sense cell i = 1..10:  W_i <- W_i + .1 (y_i - p_i) x / |x|^2
6       x <- (y, p11..64)        sense cells take what was heard AND done, the others what the wires bring
REPLACES all of ringc.h (steps 1-7; hand table D with Q, A, X) and the learning of loop5.h (P, S, trust, governor, settling, inner spark, birth run).
In the measured program the senses touch the cells along ten random directions instead of being cells 1-10. Because the turning is random this is the same law (16 births: right limbs 23.8 against 23.5 of 24, own depth 22.8 against 19.9, within the spread between births).

## lines_out
The eight lines of ringc.h, one by one.
1. Own turn: strike; others' turn: rest. DROPPED, at a loss: it no longer rests while others sing.
2. Answer awaited: do not strike; after 8 looks strike again. FALLS OUT: in silence x does not move, so every tick is simply another try from the same state.
3. The catch: step only if this was the sound of this very stroke. FALLS OUT in a world that answers with its own sound; there is no echo to check.
4. Whose turn is it (running mean). DROPPED together with 1.
5. The hand table learns only from its own strokes. GONE, because there is no hand table.
6. No answer: stand still; but in the others' turn go on through a rest. First half STAYS (the one line left). Second half dropped: it no longer carries a song through a rest.
7. The cut to .98. FALLS OUT: the inner cells cannot grow (by_form, E).
8. The inside learns only in others' turn. FALLS OUT: learning from its own strokes is neutral on average (by_form, C).
So 8 go out and 1 comes back: the first half of old line 6.
Stores out: D, Q, A, X, S, P. Left: x and W.
Constants out, about 22: ridge, wear, 8 lags, first answer .25, running mean .3, factor 2, .98, hiss rate .02, lam, eps, e, soft, spark, half, quick, trust, start values, and those of the birth run.

## lines_in
WHEN-THEN: one, "no sound, no moment".
FORM LINE put in by my hand: "the limbs do what is foretold of them". It holds at every tick and names no limb and no occasion, but it is wiring chosen by me.
BIRTH CONDITION: one, the limb rows start at 0, so a newborn only trembles. It is needed. With random limb rows the law fails (depth 1.5, right limbs 4.6 of 24, luck 4).
CONSTANTS: five. Fine means about as good; 16 births, 2 h.
- gain .1 (fine from .03 to .1; .2 weaker; 1 fails)
- limbs felt .1 as loud as notes (fine from .01 to .3)
- strength 1.5 (fine from 1.25 to 2, but at 2 lives stand still for up to half an hour)
- tremble .35 (fine from .25 to .4; it was .03 in the ring)
- whisper .5 (any value between the hiss and a note)
SIZES: 64 cells, 4 ears, 6 limbs.
IN THE WORLD, not in the being: 24 places, 3 tries, bar .6, falls back with its first note.

## by_form
A. HAND HELD -> WIRES STOP. Unanswered, the box falls back once and is then silent. By line 4, x and W stand still to the last bit. This holds in a room where nobody else makes sounds.

B. LEARNING OFF FROM BIRTH -> A LOTTERY. The limb rows stay 0, so a = tremble, whatever is heard. Switched off later, the hand is a fixed function of what was last heard and done, and cannot follow a change of the world.

C. THE RATCHET. This is why it climbs, with no line that says "good".
- Take one place with T tries. x does not move between tries, so all tries come from the same habit d. Let P be the chance that a try is answered, and sigma the tremble.
- Lived is either the first answered stroke or the T-th tick, whatever was struck then. Hence mean change of d = .1 (1-(1-P)^(T-1)) (E[a | answered] - d).
- Let h(a) be the chance of being answered given this limb's stroke a. For a bell-shaped tremble, E[a | answered] - d = sigma^2 E[h'(a)] / E[h(a)].
- For the right limb h is even and rises with |a|, so this has the sign of d: habit grows. For a wrong limb h falls with |a|, so habit shrinks.
- With one try (T = 1), or with every tick lived, the first factor is 0 and nothing can grow. That is why core/self (11:10) failed.
- Checked against direct simulation of one place: same to about .0002.
- NOT by form: that 24 places overlaid in 64 cells leave each other alone. That is only measured.

D. PRICE IN TIME. A lottery passes a place with chance 1-(5/6)^3 = .42, so hearing place 24 once takes it about 19 years. The ratchet holds a place after about 79 visits (one-place count), so time grows with the square of the depth: about 1.2 h for 24 places.

E. NO HOWL. The 54 inner rows come from a turning and cannot enlarge x. Ten of 64 cells are overwritten at every moment, so the past fades (largest root .95, at most .98 in 200 births). No governor and no cut are needed.

F. HEARING IS NOT ENOUGH. In a being that only listens the limb rows stay 0.

G. NEVER STUCK FOR LONG. The cap lies on the habit and the tremble on top, so even a full-strength wrong habit is beaten about every 75 s on average.

ONE SHAFT. Learning and stepping are the same line with the same error. Both need a sound. A sound needs a stroke within the last 3 ticks. Every stroke is W plus chance. The one slipping place: in silence the limbs try without a step.

WHY THIS IS NOT THE CLOSED "LEARNING FROM ITS OWN PLAYING" (.99 to .41). There what came back was the echo of its own stroke, so an error of the hand came back as truth. Here the note belongs to the place and does not contain the stroke. A wrong or weak stroke decides which true pair is met; it can never bend one. The limb rows do learn from its own strokes, and by C that is neutral or upward, never a pull to ruin. In a room that echoes, this argument is gone, and so is the effect (weak, 4).

## measured
READING. Law and constants were frozen first (frozen.sha), then read once on births 2017-2048 (32) with boxes never used before. Those births had served earlier forms; their wires and boxes are new here.

QUESTIONS
- notes: foretells the right next note, of 24 (luck 1)
- limbs: the right limb is the strongest drive, of 24 (luck 4)
- depth: middle of 25 rounds by its own hand, learning off
- alone: mean depth in the quarter hour after that life, own hand, learning on

LIFE OF 2 H: notes / limbs / depth / alone
own hand 18.9 / 23.5 / 20.8 / 19.5
lottery 4.4 / 8.4 / 1.5 / 7.5
copied (strokes of another birth living in its own box) 3.4 / 5.6 / 1.5 / 5.1
in turn 2.8 / 5.6 / 1.8 / 5.3
always the same 2.1 / 4.9 / 1.0 / 4.4
only listening to a good player 20.8 / 3.9 / 1.0 / 5.0
strokes of another birth living in the SAME box 19.0 / 23.6 / 21.7 / 19.2
led by a perfect hand 24.0 / 24.0 / 10.2 / 7.1
learning off 1.4 / 4.3 / 1.0 / 5.1
every tick lived 2.0 / 3.9 / 1.2 / 1.6

LIFE OF 8 H: own 20.2 / 23.8 / 21.8 / 20.0; lottery 4.9 / 8.7 / 1.6 / 7.7; copied 3.8 / 5.2 / 1.5 / 4.4.

BIRTH BY BIRTH, 2 h, notes
- own - lottery +14.5 +- .7, won in 32 of 32
- own - copied +15.5 +- .7, won in 32 of 32
- It is not the amount of sound. Own 2 h (38,900 sounding moments) beats lottery 8 h (57,400) by +13.9 +- .8, 32 of 32.

GROWTH. Mean depth of its rounds per quarter of the 2 h: 7.1, 15.8, 18.8, 19.6. The lottery stays at 1.73.
THREE DAYS WITHOUT A BREAK (16 practice births): 17.1 in the first 6 h, then flat at 19.2 to 19.9. No rot, no further growth.

THE PRESENT RING (ringc.h) in the same box: no hard stroke and no sound in 32 births. With my tremble of .35 it stays at 1.2 deep.

TRIES. About 490 settings of its own hand before freezing, on births 2001-2016 (six of them also on 2017-2048); all result folders are kept. One batch was void because a build had failed; it was run again.
SLIPS, put right before freezing: in early batches the "other birth" was 3001-3048, and one probe used box numbers 9001-9016. No being was born from a number of 5001 or above.

PROPOSED LINE FOR ONE READING ON UNSEEN BIRTHS, 2 h
- own - lottery at least +10 notes, won in at least 90 of 100 births
- hand held: at most one more moment, then wires exactly unmoved
- learning off from birth: limbs 4 +- .7
- one try only: depth below 1.3

## room
THE BOX THAT SINGS ON ONLY IF IT IS ANSWERED. It has 24 places, each with its own random note (one tick long) and its own right limb among six. It waits 3 ticks for a hard stroke of the right limb, then sounds the next note. Wrong strokes are dumb. Unanswered, it falls back by itself with its first note and waits there without limit. What lies deep can be heard only by a hand that knows the way.

PRICE, notes known of 24 after 2 h (after 8 h):
- perfect chooser 24.0 (24.0)
- lottery 4.4 (4.9)
- stay with what was last answered 4.0 (4.4)
- in turn 2.8 (2.8)
- always the same 2.1 (2.2)
Mean depth of a round: 24.0 / 1.73 / 1.57 / 1.75 / 1.03.
By form the lottery's reach grows only with the logarithm of time: 11.3 deepest in 2 h, 12.8 in 8 h.
With 2, 4 or 6 tries instead of 3, perfect stays at 24.0 and the lottery at 3.7, 4.9 and 5.7. For comparison, the old room of boxes gave perfect 3.7 against lottery 4.0 of 4.

SECOND ROOM, tried and NOT recommended: four boxes of 8 places, to choose WHICH box. Right limbs of 28 after 2 h: chooser with full knowledge 15.1, lottery 10.6. That price is too small. Own hand reached 18.4 there, copied 5.9. It has favourites (its commonest box takes 47 of 100 starts, luck 25).

## rival
STRONGEST: A LIST ("at this note, strike what was answered here before; if nothing yet, by lot"). It is better at this toy, plainly.
- It plays 23.2 deep in the first half hour and 24.0 at the end. Own hand: 7.1 and 19.6.
- The same law led by the list knows 24.0 notes (own 18.9) and 24.0 limbs (own 23.5).
- But a being led by the list, or by a perfect hand, cannot go alone: 8.7 and 7.1 deep in the next quarter hour, own 19.5 (own ahead in 30 and 31 of 32 births). Its first round goes 22 deep; after its first slip it is lost, because it has never fallen from the middle.

SECOND: A TAPE OF THE LAST SIX MOMENTS in place of the wires, same law and same questions. 2 h: notes 13.2 / limbs 23.4 / depth 20.3 / alone 18.4. The wires foretell better (+5.7 +- .8 notes, 29 of 32 births). The hand is no better than the tape's (limbs +.1 +- .2, alone +1.1 +- .7).

So the claim is the meshing, not cleverness.

## deciding_cut
BOTH CUTS HOLD, by form and in the numbers. 32 births.

HAND CUT -> WIRES. Hand held from the middle of life: .91 more moments on average (never more than 1: the box falling back), after that wire change exactly 0 in 32 of 32.

LEARNING OFF -> HAND
- From birth: the hand is a lottery. Right limbs 4.3 of 24 (luck 4), depth flat at 1.25, against 19.6 with learning.
- From the middle of life: the hand goes on as it was and stops growing (18.3, then 18.1). In a world that stays the same, this cut shows little.
- When the box is given new right limbs at that moment, it shows everything. With learning, depth falls from 19.4 to 2.7 in the first quarter hour and is back at 18.8 after 2 h. Without learning it stays at 1.2 for good.

The form also said what must fail, and it does. One try only: 1.19 deep (lottery 1.20). Every tick lived: 1.65. Both flat.

## weak
1. IT KEEPS NOTHING IT DOES NOT PRACTISE. This is the worst point. After 2 h in another box, the first quarter hour back in the old one goes 3.1 deep; a newborn goes 4.7. A quarter hour of other people's songs takes the next quarter from 20.6 to 7.4. Silence costs nothing. Putting the old table P back does not cure it: it either keeps and hardly learns (3.3 deep) or learns and forgets (12.8, then 4.5). Keeping is another gear, and I have not drawn it.
2. LOST AGAINST THE RING: singing back a heard tune, going on alone with a tune, resting while others sing. This is a new heart for rooms that answer, not a part to add to the ring.
3. CRUDER EAR. After three minutes of a song it still misses 7 % of the next sound; the year's law misses less than .1 %.
4. IT NEEDS THE WORLD'S HELP. Wrong strokes must be silent (if they sound too: 1.64 deep, lottery 1.73) and there must be at least two tries. With hiss .15 depth falls to 10.9, with .2 to 6.3, with .3 to luck.
5. THE BOX WAS BUILT FOR IT. "Choosing" means which limb at which place. It never prefers the new, and once the box is known it goes round.
6. NEVER PERFECT. It levels off near 20 of 24 because the tremble never calms. Asked at the end, 4 of 32 births (2 h) and 2 of 32 (8 h) do not get beyond the first places.
7. THE INSIDE NEVER LEARNS. Only the 640 wires into the ten sense cells change; the 54 inner cells are a fixed echo of what was heard and done.
8. NOT LITERALLY ONE MULTIPLICATION. With gain 1 step and learning would both be x' = W'x, but then it fails (2.2 deep). The wires go only a tenth of the way.
9. "CHOSEN BY ITSELF" is not magic: another birth's strokes in the same box teach just as much. What counts is that the strokes fit the box.
10. OLD WRONG HABITS are not unlearnt by failing, only shaken off by the tremble. The longest quiet in 8 h was 3.7 minutes.

## forbidden
1 organ per ability: clear. The limb rows are the hand, but they are rows of the same W under the same law.
2 counted memory: clear. No slots, counters or copies; places lie over each other in the same wires. The only counter is in the box.
3 rules of action: NEAR. "The limbs do what is foretold of them" is my wiring. It has no "when" and names no limb.
4 wishes and rewards: NEAREST, and the doubter should press here. The change of the limb rows has the same algebra as a reward rule whose reward is "something sounded". Against that: no number says good, every sound teaches equally strongly, and every visit to a place ends in exactly one lived sound whether answered or fallen back, so no visit is paid more than another. The climb comes only from which stroke stood last before the sound; with one try it vanishes although just as much sounds. A strict reader may still call it a reward.
5 signals for good, familiar or surprising: clear, except that the bar .5 is my definition of "a sound".
6 borrowed brains: clear, it starts from a random turning.
7 movement added to look alive: the tremble rose from .03 to .35. It is the only source of anything new; without it, by form, no first sound ever comes. It is used for learning, not for looks.
8 old idea under a new name: it IS old; see family.
9 patching after a miss: once, before freezing, I moved the strength limit from the stroke to the habit after lives had got stuck. A line changed place; none was added.
10 brute size: clear. 64 cells, lives of 2 h.
11 "it will work": bars are given at the end of measured.
12 passing in shares: each birth had one box. One being cannot hold two boxes, so nobody should say that it can.

## family
NOTHING HERE IS A NEW IDEA. The parts are old; what may be ours is that one line does all three jobs and that the climb follows from which moments are lived. Looked up today, mostly from search results and summaries, not full papers.

- Closest: Guthrie's learning by contiguity, where the last movement before the situation changes is the one kept, without reward. https://www.instructionaldesign.org/?p=121 ; last-response principle: https://tecfa.unige.ch/themes/sa2/act-app-dos2-fic-contigui.htm and https://open.library.ubc.ca/collections/831/items/1.0106303
- James: a movement foretold is a movement done. https://psychclassics.yorku.ca/James/Principles/prin26.htm
- Learning automata, "reward-inaction": change after success, nothing after failure. https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/kaelbling96a-html/node10.html
- Williams 1992 (REINFORCE): same algebra for the limb rows. I could not open the paper; the form for bell-shaped units is from memory. https://link.springer.com/doi/10.1007/BF00992696
- Self-imitation learning. https://arxiv.org/abs/1806.05635
- The net: an echo state network with its outputs fed back. https://www.ai.rug.nl/minds/uploads/ESNScience04.pdf
- The wire rule: normalised least mean squares. https://en.wikipedia.org/wiki/Least_mean_squares_filter
- "First return, then explore": here it happens without being told. https://arxiv.org/abs/2004.12919
- The room: a combination lock, "deep sea". https://arxiv.org/abs/1703.07608 and https://arxiv.org/abs/1908.03568
- The passive kitten: hearing without doing. https://www.simplypsychology.org/held-and-hein-1963.html
- Led by a perfect hand, lost after the first slip. https://arxiv.org/abs/1011.0686
- Habits that keep themselves up. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4126554/

OUR OWN CLOSED TRIES
- core/self (11:10): the same wish, but every tick was lived. Proof C says why it could not grow.
- core/gear proto1.py, shaft1.py, props.py: earlier one-shaft tries, set aside.
- howl: closed; not needed here, because nothing inside can grow by itself.
- core/habit: the hand followed what was learnt, but choosing was worth nothing there. This room mends that.

## files
All in D:/ATANOR-experiments/world-first/core/next/one_law/ ; nothing outside this folder was changed.

THE DRAWING
D:/ATANOR-experiments/world-first/core/next/one_law/shaft.h (the law, one page)
D:/ATANOR-experiments/world-first/core/next/one_law/shaft.c (the box, all lives, the questions, the cuts)
D:/ATANOR-experiments/world-first/core/next/one_law/frozen.sha (fingerprints from before the final reading; copies in shaft_frozen.h.txt and shaft_frozen.c.txt)
D:/ATANOR-experiments/world-first/core/next/one_law/build.sh (build with: bash build.sh shaft)
D:/ATANOR-experiments/world-first/core/next/one_law/final/ (final reading, cuts, predicted failures; pair.txt = birth by birth)
D:/ATANOR-experiments/world-first/core/next/one_law/ratchet.py (proof C in numbers)
D:/ATANOR-experiments/world-first/core/next/one_law/tab.py and pair.py (tables)
Example: ./shaft.exe 2 2017 own room=1 then=.25

PROBES
D:/ATANOR-experiments/world-first/core/next/one_law/boxes2.c and boxes2_out/ (four boxes)
D:/ATANOR-experiments/world-first/core/next/one_law/keep.c, sure.h, shaft_test.h, songs_old.c, with s5/ and s6/ (keeping, songs, old table P, birth condition, three days)
D:/ATANOR-experiments/world-first/core/next/one_law/ring_here.c and s7/ (the present ring in this box)

WORKSHOP, all earlier tries including the bad ones
D:/ATANOR-experiments/world-first/core/next/one_law/one.h, lock.c, boxes.c
Folders price, grid, grid2, g3 to g10, main, main2, main3, boxes_out, s1 to s4. g8/ and g10/ hold only the last line of their scans, and main3/ only some; the other numbers of those scans exist only in my run log.

