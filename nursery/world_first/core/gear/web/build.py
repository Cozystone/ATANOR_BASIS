"""ring.html + ring_engine.js -> one page.   python build.py"""
e=open('ring_engine.js',encoding='utf-8').read().replace("if(typeof module!=='undefined')module.exports={Ring,Tune};",'').strip()
p=open('ring.html',encoding='utf-8').read().replace('/*ENGINE*/',e); o=r'D:\ATANOR-experiments\2026-09-19\developmental-research\reports\고리 코어\맞물린고리.html'
open(o,'w',encoding='utf-8',newline='\n').write(p); print(len(p.encode()))
