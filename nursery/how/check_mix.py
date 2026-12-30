# compiles what dose_mix.py will really run, without the card
import os, sys
p='night/calm/dose_mix.py'; s=open(p,encoding='utf-8').read(); s=s.replace('assert MIX % 16 == 0;','assert not MIX & 15;'); open(p,'w',encoding='utf-8',newline='\n').write(s)
T=open('night/calm/dose_led.py',encoding='utf-8').read(); k=s.index("b_ = '''")+len("b_ = '''"); b=eval("'''"+s[k:s.index("'''",k)]+"'''"); compile(b,'b_','exec')
g={}; os.environ['KEEP']='1'; os.environ['CUTS']='ccccaaaa'; exec(T[:T.index("exec(compile(S_")],g); exec(b,g); compile(g['S_'],'S_','exec'); S=g['S_']
for l in S.splitlines():
    if 'Y.lives(E.named(th[ix])' in l or 'mo_' in l or 'MIX =' in l: print('>>',l.strip()[:520])
print('whole lesson compiles')
