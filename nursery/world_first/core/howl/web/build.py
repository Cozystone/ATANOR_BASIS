"""howl.html + howl_engine.js -> one page.   python build.py"""
e=open('howl_engine.js',encoding='utf-8').read().replace("if(typeof module!=='undefined')module.exports={Howl,Tune};",'').strip()
p=open('howl.html',encoding='utf-8').read().replace('/*ENGINE*/',e); o=r'D:\ATANOR-experiments\2026-09-19\developmental-research\reports\고리 코어\울림고리.html'
open(o,'w',encoding='utf-8',newline='\n').write(p); print(len(p.encode()))
