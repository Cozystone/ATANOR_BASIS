# one.sh PROG N H NOJ SLOWEST QUICK D0 D1 SEED : one short life, its last line, with what it was in front
[ "$4" = 1 ] && export NOJ=1; export QUICK=$6 D0=$7 D1=$8
r=$(timeout 300 ./$1$2.exe .66 $9 $3 10 1.5 .5 $5 1e-5 | grep "day 0.65")
echo "$1 N$2 $([ "$4" = 1 ] && echo noloop || echo joined) slowest $5 quick $6 gap $7-$8 seed $9 :: $r"
