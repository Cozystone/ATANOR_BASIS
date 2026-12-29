#!/bin/bash
# ten reckoned days in the drawn room, asked once a day : own hand, lottery, one who knows, doorkeeper, straight-line hand
for h in 0 1 3 7; do ./run.sh long10_h$h how=$h hours=240 era=24; date; done
./run.sh long10_line how=0 hand=3 hours=240 era=24; date
echo done
