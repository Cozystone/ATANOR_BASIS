"""Does living in many rooms make each one quicker to learn? Same number of lives in that room, one-room infants against the nine-room infant."""
import json,glob,re
from pathlib import Path
import flock as F
for net in ('hebb','gru'):
    f=Path(f'out/infmix-{net}_ADFGHMPRS_1.json')
    if not f.exists(): continue
    for e in json.loads(f.read_text()): print(net,'nine rooms, updates',e['u'],'lives a room about',f"{e['u']*2048//9//1000}k",{k:(e['hidden_fed'][k],round(F.gap(e,k),2)) for k in 'ADFGHMPRS'})
