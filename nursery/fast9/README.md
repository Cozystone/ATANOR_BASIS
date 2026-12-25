# fast9: two memories heard together, a learnt hand, a sense of taste

The nursery in which the infants of the **second judgement of gate 3** are reared. The rooms are the rooms in seconds of `../fast4` (see `SECONDS.md` there) and the world of lands of `../fast5`; the brain is the brain of `../fast4` with the parts below. A brain is one row of 247 874 numbers; which parts it has is a sum of gifts (bits).

## Parts, and who made them

*Given* means that the designer built it in before birth. What goes through it is learnt.

| gift | part | what is given | what is learnt |
|---|---|---|---|
| 256 | second memory sheet | cells that add up what a look, a place, a lamp and a sound say | what to write, what to ask, when to forget |
| 268435456 + 512 | joined bank: sixteen sheets of twelve cells | a cell multiplies what five senses say (look, place, lamp, sound, what had just been felt); its key is brought to length one; the lot decides at birth which ears start open; every sheet keeps a record of its own squared errors that fades by a fixed .98 a second, and by a fixed law those that erred less of late are heard more (a running surprise, reckoned by hand, used inside the bank only and never told to the core); written: what was just touched, or the rest; asked: always the three things in view and the rest | which ears of a sheet are open, what its cells answer to, how fast it writes and forgets, how sharply the record counts |
| 1073741824 | both are heard | the weighing cells have wires to both memories | whom to believe |
| 536870912 | learnt hand | the form of the old notebook of the hands: a table of four acts by four ends, the end told as one of four places, moved by its own error, and wishes for places turned into acts through it | eighteen numbers: what to expect at birth (sixteen), how far one try moves it, how long it holds. Grown up it is nearly the old notebook again (one try moves the belief by .8 to .95) |
| 536870912 + 8 | ... that expects in shares | where an act may lead adds up to one | the shares |
| 4194304 | taste | after an act the infant feels what the act itself did to its body, a second, with hunger left out and before the belly is stopped at empty, at full, or by whoever holds it up; so harm is tasted on an empty belly, and in the room of ripening food the size of a bite tells how late it was | what to make of it; the choice of acts is still taught by its own wholeness alone |
| 134217728 | trust that does not hang on pace | a sheet's error is counted by the share of it this look mended | |
| 2048, 524288, 1048576 | time | gates open and close by the seconds gone by, not by looks; thought hears a whole second of a short look; the core stays in the present | how fast each gate runs |
| 262144 | all or none | a gate of the core that opens wide finishes its whole step however short the look; one that opens a little opens by the second | |
| 1024 | a rest is an episode too | resting is remembered like touching | |
| 16777216 | *a rule of the rooms, not a part* | a bite is felt by the second, as everything else is (does nothing beside the taste, which is itself told by the second) | |

Given to every brain here, whatever its gifts: a sheet of 12 by 24 written by its own error; an echo of its last act, of what it touched and felt; an empty head at the start of every life; a cap on how sure a wish may be (FIRM 4.3); and a **second teacher**: besides the choice of acts, taught by the change of its own wholeness, the memories and the wires that hear them are also taught to guess what the act just done will feel like (weight 1; with gift 4194304 the target is the taste).

Tried here and not taken: the ear for the scene (2097152). Never given: what is good, how to move, what to write into a memory, whether something was met before, which of the two memories to believe. No wire tells how many seconds went by; but everything that fades or opens reckons by the exact seconds, and belly and feeling often let them be known. (An earlier list here also named "what to write or recall, when to forget, how many seconds went by": too strong, corrected on 12-25.)

Which of these the judged infants have, and why, is in `research/E31-small-gates.md`; the rules by which parts were taken or left out were published before the scores.

## Files

- `life.cu` a whole life, rooms and brain, one thread a life · `learn.cu`, `bank.cu`, `lead.cu` the pushes on the wires · `joint.cu` the joined bank told life by life instead of by big tables (three times less work; `OLDJOIN=1` in the environment takes the old way)
- `plain_5.py` the same brain written out slowly in plain torch; `t28.py GIFTS GIFTS ..` lives and learns in both and compares every push (agreement: living better than one part in a million, learning about one part in a million)
- `rear.py RUN` rears what is written in `runs/RUN.txt`; every run file carries its rules, written before any score
- `verdict_second.py` the clerk of the second judgement: gives no verdict if a paper is not whole, was read with another net, or if the three judges disagree (`bell.py`); `alone.py`, `lines.py`, `paces.py`, `clockN.py` the readings it takes; `doubt/extra.py` the side readings that choose the words which may be said beside a line
- `readings/` small readers and the scripts that made each change to the code
