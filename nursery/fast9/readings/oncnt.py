"""rooms opened (+.15 over wiped) by birth: python tmp/oncnt.py TAG UPD .."""
import sys,re
for t,u in zip(sys.argv[1::2],sys.argv[2::2]):
    for l in open(f'trial/{t}.log',encoding='utf8',errors='replace'):
        m=re.match(r'\d\d:\d\d '+re.escape(t)+r' (\d+) '+u+r' \|',l)
        if m: s=[(a,float(b)-float(c)) for a,b,c in re.findall(r'\| (\S) (\S+) wiped (\S+)',l)]; print(t,u,m[1],sum(d>=.15 for _,d in s),'of',len(s),'| short',' '.join(f'{a}{d:+.2f}' for a,d in s if d<.15))
