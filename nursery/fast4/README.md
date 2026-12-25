# fast4: the rooms move in seconds, and so does the brain

Up to `fast3/` everything ran in beats: one look, one act, one beat. Here the eight rooms run in seconds (`SECONDS.md` is the rule sheet) and an infant looks whenever it looks: once, twice, four times a second, or at uneven moments .25 to 2 seconds apart. At one look a second the lives are the old ones, number for number (`t27.py`).

The infant is never told how long it was between two looks. Its own gates act over that time.

| gift | what the designer gives | what has to be learnt |
|---|---|---|
| 1 HANDS | a map of where each of its own acts led last | what to do with it |
| 2 AFTER | an afterimage of the last scene (no longer needed: see `research/E31-small-gates.md`) | how much of it to use |
| 8 UNSURE | an act not yet tried in this life carries .7 of the wish of its birth place and .1 of each other end | nothing |
| 256 TWO | a second small sheet, asked about a thing in its setting | what to write, which sheet to trust |
| 1024 STILL | a rest is an episode too: it is stamped on the second sheet with its scene, and resting is weighed like a thing | what came of resting, and when to rest |
| 2048 TIME | every gate (what the core keeps, what the sheets keep, how firmly they are written) opens by the seconds gone by since the last look | what to keep, for how long |
| 524288 GLANCE | what is thought at a look is made of a whole second of it, however short the look; what stays moves on only by the seconds gone by (no wire) | when to open the gates |
| 1048576 PRESENT | with GLANCE: only what is recalled is made of a whole second; the core stays in the present and is the clock (no wire) | to keep time |
| 262144 AON | all or none: a gate of the core that opens nearly all the way finishes however short the look (no wire) | which gates to open wide, and when |

One more bit is a rule of the rooms and not a gift: 16777216, a bite in the food room is felt by the second like every other feeling (`SECONDS.md`, mended 12-25 09:36). Infants without it were reared under the old exception.

Not all of these are in the brain that is judged: every part is left out once in births reared beside the others, with the line written into the run's file before any score (`runs/tlook10.txt`, `rlook2.txt`, `tlook11.txt`, `tlook12.txt`).

Tried and left out: 32768 (three learned gates by which a look may count for more than its seconds), 131072 (forgetting always by the second), 4096 (a thing met is written as firmly however short the look), 8192 (the setting multiplies the key of a thing), 16384 (one look can write an experience whole), 512 (the setting also holds what had just been felt), 65536 (a second leaves the same trace however often it is looked at), 8388608 (in the core a thought finishes what opens wide), 33554432 (a bite takes a second to eat); of the childhoods: `runs`, `quick`, `meets`, `green`.

| file | |
|---|---|
| `life.cu` | nine rooms and the brain, one thread of the card for a life |
| `learn.cu`, `engine.py` | whole-life PPO, every loop over the looks one stroke on the card |
| `plain_5.py` | the slow judge's net, written plainly |
| `rear.py` | rearing; its header lists every setting. `runs/*.txt` are the runs as they were |
| `t26.py` | uneven lives and every push against the slow judge's net, differentiated by torch in double |
| `t27.py` | at one look a second the new nursery is the old one |
| `paces.py`, `clockN.py` | the eight rooms at 1, 2, 4 looks a second and uneven; the timing ruler of room N |
| `lines.py`, `strict.py`, `led.py`, `hungD.py` | the stricter readings |
| `verdict.py`, `readings/hard4.sh` | the published lines of the stricter gate 3 applied to all readings of an age; written before the judged infants' first exam |
| `verdict_guarded.py` | the same thirty-six lines, but gives no verdict unless ages, sheets, lives, births and gifts are the published ones; this is the one that is used |
| `bell.py` | how far the three judges lie apart; rings (no verdict) beyond the limits written down before the scores |
| `parts.py` | what each of the three disputed parts is worth, eight births with it against eight without |
| `doubt/` | scripts of the three doubters and of the one who checked them: hand-written beings that pass a line by a cheaper way, leaks, slips of the scoring sheet; `doubt/extra.py` gives the side readings |
| `alone.py`, `floors.json` | nobody holds the belly, and the best memoryless habit in the same terms |
| `judge/slow5.py` | the eight rooms in seconds written a second time by somebody else from `SECONDS.md` alone, on the processor |
