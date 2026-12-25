# A life of many rooms in one land (room kind V, begun 12-25 12:26; for the second half of gate 5: the more it has learnt, the faster it learns)
One life passes through many rooms, one after another, without a break. What is found out in a room is of no use in the next one; what is true of the **land** holds in all of them. Whoever finds out the land learns each new room sooner. Nothing tells the infant that there is a land, which land it is, or that a new room has begun, except that the things look different.

**Body** as in the other rooms: three places with one thing each (a look of 8 numbers, length 1), a lamp (0 or 1), a sound (8 numbers), the belly; four acts: act 0..3 leads to an end 0, 1, 2 (the hand on that place) or 3 (no place, rest).
A second is a scene. What happens at the start of every second, in this order: (door) -> lamp and bell -> order of the things -> which one is good.

**The land, drawn at birth, the same for the whole life**
- hands: straight (act i leads to end i) or crossed (one of the 23 other orders of the four ends, each as likely; until 12-25 13:25 the straight one was among them, so that one childhood life in a hundred was in truth of a kind said to be never lived: found by the slow twin).
- the sign that counts: none | the lamp | the bell. Lamp and bell flicker in every life whether they count or not: at birth each is on or off by a fair coin; at the start of every second each flips with chance .15. The sound heard is the tone of the bell's state: two tones a life, two random directions of 8 numbers of length 1.
- what worth follows: **thing** | **place** | **taste**. A taste is a random direction t of 8 numbers, length 1.
- 2 x 3 x 3 = 18 kinds of land, number q = hands + 2 * sign + 6 * worth (hands 0 straight 1 crossed; sign 0 none 1 lamp 2 bell; worth 0 thing 1 place 2 taste). **Never lived, asked only in the exam: q = 3, 4, 7, 8, 12, 17** (every piece and every pair of pieces is lived in other company). Kinds are equally likely.

**A room, drawn anew at every door**
- three new looks (random directions of length 1), a good number g in 0..2, a shift s of 1 or 2.
- Doors: the first at second 0. In the exam every 8 seconds. In childhood a room lasts 5 to 11 whole seconds, each length as likely.
- At a door nothing else changes: belly, lamp, bell, tones, hands, sign, worth, taste go on.

**Every second** the three things stand in a new random order (all 6 equally likely): place j holds thing o[j].
- c = 0 if no sign counts, else the state (0 or 1) of the lamp or the bell that counts.
- thing: the good place is where thing (g + c * s) mod 3 stands. place: the good place is (g + c * s) mod 3 itself. taste: the good place is the one whose look x has the largest t . x if c = 0, the smallest if c = 1.
- The hand on the good place: belly +.15 a second; on another place: -.075 a second (times `harm`); no place: 0. The belly sinks by .05 * hunger a second, never above 1; at 0 the being is dead. The exam holds the belly at .2 or more; childhood does so in half of the lives.
- The right act is the one that leads to the good place. It is asked at every look (probe is always on).
- Looks may come 1, .5, .25 seconds apart or unevenly, as in SECONDS.md: a scene lasts its whole second however often it is looked at; gains and losses go by the second.
- Life: 128 seconds in the exam (16 rooms).

**Readings** (exam form, one look a second, belly held)
- W(k): wrong acts in room k, of 8. F(k): wrong at the first look of room k. `fast5/lands.py`, `fast5/gain.py`.
- the same with something taken away: memory wiped at every look | everything wiped at the doors | everything but the notebook of the hands (gift 1) wiped at the doors | lawless: the whole land drawn anew at every door | **lawless but for the hands**: hands stay, sign, worth and taste are drawn anew at every door | the belly set back to .5 at every door.
- **Carried** = the smaller of two differences in rooms 9 to 16: (everything but the notebook of the hands forgotten at the doors) - (plain), and (law new at every door, hands stay) - (plain). One alone can be got by a trick: a memory that never lets go of anything loses .6 when the law keeps changing although it gains nothing from room to room (and would do better forgetting), and a warm-up is lost by forgetting without any land being known. **Growth** = what is carried in rooms 9 to 16 less what is carried in rooms 2 to 4, again the smaller of the two.
- Of fifteen tricks tried (warming up, shyness of new things, haste when hungry, resting after pain, weak feelings unnoticed, the hands alone, all at once) none carries more than .1; the one who learns the land carries 1.07 (`lands/ceiling`, `lands/critic`).
- **Third look**: in the land straight / no sign / place counts the good place stays while the things change order every second. Who takes worth to follow the things is misled again at the third look of a room; who has found out that here the place counts is not.
- The official judge is `judge/judge5.py`: slow rooms written from this sheet by another hand (`judge/lands_slow.py`), the plain net, the processor. The lines are in `judge/verdict5.py`.

**Childhoods**: lawful (the land stays all life) | lawless (`lawless=1`: from the second room on the sign, what worth follows and the taste are new at every door; the hands stay, since 12-25 13:31) | a livelier lamp (`lampR=.4`: in half of the lives lamp and bell flip with chance .4 a second instead of .15).

**Ceilings** (12-25 12:48, 21,600 lives, one who reasons perfectly: exact about hands, sign, thing, place and shift; the hidden taste by a cloud of directions a life that fit everything met so far, thinned and moved after every room; four times as many directions change nothing (-.002 +- .002); chance error .01 or less)
| who | room 1 | 2 | 3 | 4 | 8 | rooms 9-16 |
|---|---|---|---|---|---|---|
| told the land at birth | .81 | .81 | .81 | .81 | .81 | .81 |
| learns the land | 2.43 | 1.30 | 1.13 | 1.05 | .95 | **.91** |
| keeps the rule, forgets the hands at the doors | 2.43 | 1.77 | 1.62 | 1.57 | 1.50 | 1.47 |
| keeps the hands, forgets the rule | 2.42 | 1.99 | 1.97 | 1.96 | 1.98 | **1.98** |
| forgets everything at the doors | 2.42 | 2.43 | 2.43 | 2.43 | 2.43 | **2.44** |
| best one-line habit (same thing, hands given, up to six things remembered) | 3.05 | | | | | 3.03 |
| chance (acts by dice) | 6.0 | | | | | 6.0 |

So nobody, however clever, comes under **1.98** in rooms 9 to 16 without having kept something about the land beyond the hands, nor under **2.44** without having kept anything at all.
One who takes only the twelve lived kinds for possible errs 5.4 and 5.7 of 8 in the never lived kinds 3 and 7: learning the twelve by heart is no way through.

**Pressure**: at the usual drain (.05) all who are right in .56 of the seconds stay full, so knowing the land pays little (+.05 wholeness over keeping only the hands); at .08 it pays +.22 and the forgetful still live 62 s in the middle. Childhood is therefore lived at drain .08 (hungerV 1.6), half of the lives held.
