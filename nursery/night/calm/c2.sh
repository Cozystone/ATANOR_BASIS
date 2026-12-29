D="WORK/life_home"; cd "WORK/nursery" && . body/oldenv.sh && export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONPATH="$D/rooms;$PYTHONPATH" ROOMFILES=home_room,home_more,home_ways CHILD="WORK/maker/life_now.pt" SAY="WORK/nursery/night/calm/c2" GB=2.6 PART=${PART:-6144} PER=2 SEE= KEEPD=2,4,6,8 EVE=4 EVEN=8 EXAM=515101 EXAMN=300 THREADS=4
R=2e-5/turn*5+grow+calls
export ARMS="^/.25/$R;^/.25/$R;^/.25/$R;^/.25/$R+hands;^/.25/$R+hands;^/0/$R+news;^/.25/$R+now;</.25/$R;[/.25/$R;[/.25/$R+news;kprw/0/$R;kprw/0/$R+hands"
python -B ../room.py 5.5 2.7 lead-calls && exec python -B night/calm/calls_life.py ${1:-c2} ${2:-8} 72 out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt
