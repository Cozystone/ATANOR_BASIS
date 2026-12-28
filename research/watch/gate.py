"""The door: no rearing longer than half an hour begins unless both watchers have passed this very design sheet.
python gate.py SHEET            says whether the door is open
from gate import door; door(SHEET)   stops a rearing whose sheet is not passed
A verdict is watch/verdicts/<first 12 of the sheet's sha256>_ga.md or _na.md, and its first line is PASS or STOP."""
import sys,hashlib,pathlib; V=pathlib.Path(__file__).parent/'verdicts'
def look(sheet):
    h=hashlib.sha256(pathlib.Path(sheet).read_bytes().replace(b'\r\n',b'\n')).hexdigest()[:12]; r={}
    for w in('ga','na'): f=V/f'{h}_{w}.md'; r[w]=(f.read_text(encoding='utf8').strip().splitlines() or [''])[0].strip().upper() if f.exists() else 'NOT READ YET'
    return h,r
def door(sheet):
    h,r=look(sheet)
    if any(x!='PASS' for x in r.values()): raise SystemExit(f'The door is shut for {sheet} ({h}): {r}')
    print('both watchers passed',h,flush=True)
if __name__=='__main__': h,r=look(sys.argv[1]); print(h,r)
