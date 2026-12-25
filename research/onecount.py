import re,sys
for l in open(sys.argv[1],encoding='utf-8'):
    m=re.match(r'(\S+) (one\w+) (\d+) (\d+) \| (.*)',l)
    if not m: continue
    c=re.findall(r'(\w) ([\d.]+) wiped ([\d.]+)',m[5]); ok=[r for r,a,b in c if float(a)-float(b)>=.15-1e-9]; no=[f'{r}{float(a)-float(b):+.2f}' for r,a,b in c if float(a)-float(b)<.15-1e-9]
    print(m[4],m[3],len(ok),'of',len(c),'| short:',' '.join(no))
