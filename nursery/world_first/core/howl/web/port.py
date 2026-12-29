s=open('howl_engine_1555.js',encoding='utf-8').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:100]); s=s.replace(a,b)
r("/* The howl, for a browser.  The same law as loop5.h and howl.h: 64 cells, 4 voices, 6 limbs, a table of what the last 8 strokes bring. */","/* The howl, for a browser.  The same law as loop5.h and howl.h (12-29 16:31): 64 cells, 4 voices, 6 limbs, a table of what the last 8 strokes bring.  Time goes on inside only as far as something is heard. */")
r("let n=0,mineness=1,looks=0,size=0;","let n=0,mineness=1,looks=0,size=0,pace=0,lived=0;")
r("/* a -> c (a - G C'h) + G C's , c <= 1 as large as it can be with |c(..)| <= RHO |x| */","/* how much time goes by: 1 when what is heard is as loud as the foretold, a half when it is a fifth as loud, 0 when nothing is heard */\n  const timely=(ss,ff)=>ss*ss/(ss*ss+(KAPPA*ff)**2+1e-300),SURE=timely(1,1);\n  /* a -> x + G ( c (a - C'h) + C's - x ) , c <= 1 as large as it can be with |c(..)| <= RHO |x| */")
r("const hear=(a,h,yy,snd,G)=>{ for(let m=0;m<M;m++)for(let j=0;j<N;j++)a[j]-=C[m*N+j]*G*h[m];let e=0;for(let i=0;i<N;i++)e+=a[i]*a[i];const c=e>RHO*RHO*yy?RHO*Math.sqrt(yy/e):1;for(let i=0;i<N;i++)a[i]*=c;","const hear=(x0,a,h,yy,snd,G)=>{ for(let m=0;m<M;m++)for(let j=0;j<N;j++)a[j]-=C[m*N+j]*h[m];let e=0;for(let i=0;i<N;i++)e+=a[i]*a[i];const c=e>RHO*RHO*yy?RHO*Math.sqrt(yy/e):1;for(let i=0;i<N;i++)a[i]=(1-G)*x0[i]+G*c*a[i];")
r("if(cut.old){ size=0;for(let i=0;i<N;i++){x[i]=p[i]+SPARK*3.4641016*(uni()-.5);size+=x[i]*x[i]}size=Math.sqrt(size);return }","if(cut.old){ size=pace=0;for(let i=0;i<N;i++){const z=p[i]+SPARK*3.4641016*(uni()-.5);pace+=(z-x[i])**2;x[i]=z;size+=z*z}size=Math.sqrt(size);pace=Math.sqrt(pace);return }")
r("hh.set(f);if(d){ii.set(p);let y1=y0;for(let t=0;t<d;t++){xx.set(ii);hear(xx,hh,y1,hh,1);y1=ahead(xx,ii,hh)[1]}}","hh.set(f);if(d){ii.set(p);let y1=y0;x1.set(x);for(let t=0;t<d;t++){xx.set(ii);hear(x1,xx,hh,y1,hh,SURE);x1.set(xx);y1=ahead(xx,ii,hh)[1]}}")
r("xx=F(N),ii=F(N),hh=F(M);","xx=F(N),x1=F(N),ii=F(N),hh=F(M);")
r("const u=oo/(oo+yy+WHISPER*WHISPER);mineness=1-u;","const u=oo/(oo+yy+WHISPER*WHISPER),G=timely(ss,ff);mineness=1-u;")
r("const rest=1e-6+2*oo/M/(1-u)+d;","const rest=(1e-6+2*oo/M/(1-u))/(G+1e-12)+d;")
r("Q[i*LT+i]+=WEAR*use*u;","Q[i*LT+i]+=G*WEAR*use*u;")
r("learnt(g,u*u);","learnt(g,G*u*u);lived+=G;")
r("const c=1-Math.pow(.5,64/HALF);","const c=1-Math.pow(.5,lived/HALF);lived=0;")
r("hear(p,f,y0,s,ss/(ss+KAPPA*ff+1e-300));size=0;for(let i=0;i<N;i++){x[i]=p[i]+SPARK*3.4641016*(uni()-.5);size+=x[i]*x[i]}size=Math.sqrt(size) }","hear(x,p,f,y0,s,G);size=pace=0;for(let i=0;i<N;i++){const z=p[i]+G*SPARK*3.4641016*(uni()-.5);pace+=(z-x[i])**2;x[i]=z;size+=z*z}size=Math.sqrt(size);pace=Math.sqrt(pace) }")
r("get size(){return size},","get size(){return size},get pace(){return pace},")
r("v:[n,mineness]}),","v:[n,mineness,lived]}),"); r("[n,mineness]=o.v}","[n,mineness,lived]=o.v}")
open('howl_engine.js','w',encoding='utf-8',newline='\n').write(s)
c=open('check.js',encoding='utf-8').read()
import sys
if 'same place after a minute' in c: sys.exit(0)            # already changed
def t(a,b,n=1):
    global c
    assert c.count(a)==n,(c.count(a),a[:100]); c=c.replace(a,b)
t("step=(oth,cut)=>{const a=nx();b.look(oth,cut);looks++;const e=nx()-Math.sqrt(.9604*a*a+3.315*nm(b.s)**2)-1e-3*1.7320508075688773*8;if(e>over)over=e};","step=(oth,cut)=>{const a=nx();b.look(oth,cut);looks++;const ss=nm(b.s)**2,ff=nm(b.f)**2,G=ss*ss/(ss*ss+(.04*ff)**2+1e-300),e=nx()-Math.sqrt((1-G)*a*a+G*(.9604*a*a+ss))-1e-3*1.7320508075688773*8;if(e>over)over=e};")
t("let s0=0;for(let i=0;i<60;i++){step(null);s0+=nx()/60}","let s0=0;for(let i=0;i<76;i++){step(null);s0+=b.pace/76}")
t("let z=0;for(let i=0;i<227;i++){step(null,{[c]:1});if(i>=167)z+=nx()/60}put('30 s after cut '+c,z/s0);","let z=0;for(let i=0;i<227;i++){step(null,{[c]:1});if(i<76)z+=b.pace/76}put('walk, 10 s after cut '+c,z/s0);")
t("if(c==='hand'){for(let i=227;i<455;i++)step(null,{hand:1});","if(c==='hand'){for(let i=227;i<455;i++)step(null,{hand:1});{const now=b.save(),w=[];b.load(T);for(let i=0;i<76;i++){step(null);w.push(Float64Array.from(b.s))}b.load(now);let X=0,Y=0,Z=0;for(let i=0;i<76;i++){step(null);for(let m=0;m<4;m++){X+=b.s[m]*w[i][m];Y+=b.s[m]**2;Z+=w[i][m]**2}}put('same place after a minute',X/Math.sqrt(Y*Z));b.load(now)}")
open('check.js','w',encoding='utf-8',newline='\n').write(c)
