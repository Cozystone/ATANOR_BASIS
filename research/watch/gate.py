"""The door that the seven colleagues of the table keep together (RULES.md; 12-30: equals who confer, not watchers).  No rearing longer than half an hour begins unless the colleague who holds the founder's words (ga) has read this very design sheet against the list and passed it.  Doubts (na) do not bar a start: they are mended on the way.  Nothing may be called a breakthrough unless both have passed.
python gate.py SHEET            says whether the door is open
from gate import door, claim; door(SHEET) stops a rearing whose sheet breaks the list; claim(SHEET) stops a claim that both have not passed
A verdict is watch/verdicts/<first 12 of the sheet's sha256>_ga.md or _na.md, and its first line is PASS or STOP.
A verdict on what came out is <the same 12>_result_ga.md or _result_na.md; claim() reads those (12-29: it used to read the verdicts on the start)."""
import sys,hashlib,pathlib; V=pathlib.Path(__file__).parent/'verdicts'
def look(sheet,what=''):
    h=hashlib.sha256(pathlib.Path(sheet).read_bytes().replace(b'\r\n',b'\n')).hexdigest()[:12]; r={}
    for w in('ga','na'): f=V/f'{h}_{what}{w}.md'; r[w]=(f.read_text(encoding='utf8').strip().splitlines() or [''])[0].strip().upper() if f.exists() else 'NOT READ YET'
    return h,r
def door(sheet):
    h,r=look(sheet)
    if r['ga']!='PASS': raise SystemExit(f'The door is shut for {sheet} ({h}): {r}')
    print('the forbidden list is kept',h,'| the doubter says',r['na'],flush=True)
def claim(sheet):
    h,r=look(sheet,'result_')
    if any(x!='PASS' for x in r.values()): raise SystemExit(f'Not to be called a breakthrough: {sheet} ({h}): {r}')
    print('both colleagues passed',h,flush=True)
if __name__=='__main__': h,r=look(sys.argv[1]); print(h,r,'| what came out:',look(sys.argv[1],'result_')[1])
