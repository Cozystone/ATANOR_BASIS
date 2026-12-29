# The small loop

A loop that runs on without a stop condition, neither dying out nor overheating, that learns what it hears, forgets what it no longer meets, and goes on when the computer is off.
It makes no energy and is not claimed to be conscious.  What was measured, what missed and what the two watchers stopped is in `research/E32-world-first.md` (12-29); the sheets are `research/designs/CORE*.md`.

- `tiny_check.c`: the smallest one, whole numbers only; walks every state it could be in.
- `loop.h`: the learning loop with one speed.  `loop3.h`: two speeds in every wire (the law of the one-year sheet).  `loop5.h`: the same with a lid on every sense.
- `year4.c`, `later.c`: a whole life, and what happens when a regular tune changes.  `year6.c`: the same lives, asked a question that cannot be answered without memory.
- `body2.c`, `whole.c`: a body with three limbs and a mobile.  The line that pushes the limb is written by hand, and says so.
- `ember.c`: the loop as a quiet background program.  `web/`: the loop in one page of a browser.
- `noise/`: why the two-speed law does badly on real, hissing signals, and the threshold that keeps itself.

Build: `gcc -O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math FILE.c -o FILE -lm`
