"""Compose the page: life.html + engine.js + the older heart view (core.html).   python build_page.py"""
t=open('engine.js',encoding='utf-8').read()
import re
old=open(r'D:\ATANOR-experiments\2026-09-19\developmental-research\reports\고리 코어\core.html',encoding='utf-8').read()
body=old[old.index('<main>')+6:old.index('</main>')]; js=old[old.index('<script>')+8:old.index('</script>')]
body=body.replace('<header><h1>스스로 도는 고리</h1></header>','').replace('id="ring"','id="hring"').replace('id="trace"','id="htrace"').replace('id="state"','class="say" id="hstate"').replace('id="speed"','id="hspeed"')
body=re.sub(r'<div class="vessel">','<div class="view"><div class="vessel">',body,count=1); i=body.index('<div class="foot">'); body=body[:i].rstrip()+'\n</div>\n'+body[i:]
body=body.replace('가장 작은 두 칸짜리를 컴퓨터에서 100년치 돌려 봤습니다. 239억 번을 뛰는 동안 세기는 0.239에서 0.261 사이를 벗어나지 않았습니다.','가장 작은 두 칸짜리를 컴퓨터에서 100년치 돌려 봤습니다. 239억 번을 뛰는 동안, 26초씩 평균 낸 세기가 0.239에서 0.261 사이를 벗어나지 않았습니다.')
js=js.replace("$('ring')","$('hring')").replace("$('trace')","$('htrace')").replace("$('state')","$('hstate')").replace("'#speed button'","'#hspeed button'").replace("addEventListener('resize',fit);","addEventListener('resize',()=>on&&fit());")
js=js.replace("function frame(now){\n","let on=false;window.__heart=h=>{on=h;if(h){fit();prev=performance.now()}};\nfunction frame(now){\n  if(!on){requestAnimationFrame(frame);return}\n")
p=open('life.html',encoding='utf-8').read().replace('<!--HEART-->',body).replace('/*ENGINE*/',t.replace("if(typeof module!=='undefined')module.exports={Living,Tune};",'').strip()).replace('<!--HEARTJS-->','<script>'+js+'</script>')
open(r'D:\ATANOR-experiments\2026-09-19\developmental-research\reports\고리 코어\고리.html','w',encoding='utf-8',newline='\n').write(p); print(len(p),'bytes')
