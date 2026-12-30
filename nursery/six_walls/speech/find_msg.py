import json,sys
p='HOME/.claude/projects/D--ATANOR-experiments-2026-09-19-developmental-research/49c3a02b-25ed-43a0-8e15-f7cc1e50b2cd/subagents/agent-a5a6a98f1d8a2cd53.jsonl'
out=[]
for l in open(p,encoding='utf-8',errors='replace'):
    if 'trust.py' not in l: continue
    try: d=json.loads(l)
    except Exception: continue
    m=d.get('message',{}); c=m.get('content')
    t=c if isinstance(c,str) else ' '.join(x.get('text','') for x in (c or []) if isinstance(x,dict) and x.get('type')=='text')
    if len(t)<12000 and 'trust.py' in t: out.append((d.get('type'),d.get('timestamp'),t))
print(len(out))
for ty,ts,t in out[-2:]: print(ty,ts); print(t[:4500]); print('=====')
