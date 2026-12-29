import sys,os
for f in sys.argv[1:]:
    p='night/%s.txt'%f
    if not os.path.exists(p): print('no',p); continue
    print('########',f); seen=0
    for l in open(p,encoding='utf-8'):
        l=l.rstrip()
        if l.startswith('LIFE'):
            if seen==0: print(l[:60],'...',l[l.find('right at'):][:300])
            seen+=1; continue
        if any(k in l for k in ('GATE','all pass','all eight','score','first three','MIDDONE','Error','error')) or l[:2]=='4 ' or l[:6]=='6 exam': print(l[:235])
