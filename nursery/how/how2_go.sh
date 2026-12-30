# (lead, 12-30 10:46)  first the voice of the room in its new form, then the lesson, only if the room speaks (sum over births and ways above +300 in both rooms)
cd "$NURSERY"; . body/oldenv.sh; export NET=fast9 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 FOOD=1 GIFTDIR=pair_three MET=1 AWAKE=0 PAIRS=1 SHEETS=16 LETNUM=1.33,.23,.836 ROOMFILES=roomLot,roomTie,how_rooms,how_gap PYTHONPATH="../na_check"
FIRST=1 python -B ../room.py 3 1.6 lead-voice > night/calm/voice_door4.txt 2>&1
AGAIN=2 python -B night/calm/voice.py 515190 750 ㋘ "" > night/calm/voice4.txt 2>&1; AGAIN=2 python -B night/calm/voice.py 515190 750 ㋚ "" >> night/calm/voice4.txt 2>&1
python -X utf8 -c "
import re,sys; v=[float(x) for x in re.findall(r'voice ([+-]\d+)',open('night/calm/voice4.txt',encoding='utf-8').read())]; print('voices',v); sys.exit(0 if len(v)==2 and min(v)>300 else 1)" && bash night/calm/how2.sh || echo "the room does not speak loudly enough: not lit"
