#!/bin/bash
# ten reckoned days under one timetable for everybody ; asked once a day
export X=brk4.exe J=8
for h in 0 1 3; do ./run2.sh one10_h$h how=$h sch=3 rstay=6 dstay=6 send=6 hours=240 era=24; date; done
echo done
