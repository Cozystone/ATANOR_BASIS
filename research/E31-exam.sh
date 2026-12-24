# the exam of cells 301-304, lines of 20:06, method fixed at 21:42.  python scripts read the grown brains; nothing is learnt here
export FIRM=4.3 GAM=.95; S=301,302,303,304; mkdir -p tmp/ex
one() { out=$1; shift; env "$@" 2>&1 | grep -v -i warn > tmp/ex/$out.txt; }; export -f one; export S
{ echo "one a_longb python long_b.py cells $S"
  echo "one b_home4 N=256 python onelife.py cells $S end 4 256"
  for k in 0 1 2 3; do echo "one c_k${k}_main KIND1=$k python onelife.py cells $S end 12 256"; done
  for k in 0 1 2 3; do echo "one c_k${k}_nonight KIND1=$k SLEEP=0 python onelife.py cells $S end 12 256"; done
  for k in 0 1 2 3; do echo "one c_k${k}_others KIND1=$(( (k+1)%4 )) KIND2=$k python onelife.py cells $S end 12 256"; done
  for k in 0 1 2 3; do echo "one c_k${k}_dice KIND1=$k DICE=1 python onelife.py cells $S end 12 256"; done
  echo "one a_longb_mute MUTE=1 python long_b.py cells $S"
  echo "one b_home4_mute N=256 MUTE=1 python onelife.py cells $S end 4 256"
  echo "one b_home4_shift N=256 NIGHT=200 python onelife.py cells $S end 4 256"
  for k in 0 1 2 3; do echo "one c_k${k}_mute KIND1=$k MUTE=1 python onelife.py cells $S end 12 256"; done
  echo "one b_home4_norule N=256 WAKE=2 python onelife.py cells $S end 4 256"
  echo "one d_back python oneback.py cells $S end 12"
  echo "one d_back_norule WAKE=2 python oneback.py cells $S end 12"
  for k in 0 1 2 3; do echo "one c_k${k}_norule KIND1=$k WAKE=2 python onelife.py cells $S end 12 256"; done
  echo "one a_longb_norule WAKE=2 python long_b.py cells $S"; } > tmp/exam.txt
xargs -P ${P:-3} -I{} bash -c "{}" < tmp/exam.txt
