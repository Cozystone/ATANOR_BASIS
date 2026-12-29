/* The howl, for a browser.  The same law as loop5.h and howl.h (12-29 16:31): 64 cells, 4 voices, 6 limbs, a table of what the last 8 strokes bring.  Time goes on inside only as far as something is heard. */
function Howl(seed=1){
  const N=64,M=4,L=6,LAGS=8,LT=L*LAGS,LAM=1-1e-5,EPS=1e-3,E=.25,SPARK=1e-3,HALF=1e4,QUICK=.05,TRUST=1e-4,TREMBLE=.01,WHISPER=.2,KAPPA=.04,RHO=.98,RIDGE=1e-3,WEAR=1e-4,STRONG=2,TAU=2*Math.PI;
  let s32=seed>>>0||1; const uni=()=>{s32=(s32+0x6D2B79F5)|0;let t=Math.imul(s32^s32>>>15,1|s32);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
  const nor=()=>Math.sqrt(-2*Math.log(uni()+1e-300))*Math.cos(TAU*uni()), F=n=>new Float64Array(n);
  const W=F(N*N),S=F(N*N),P=F(N*N),C=F(M*N),x=F(N),D=F(M*LT),Q=F(LT*LT),A=F(LT),B=F(M*L),z=F(LT),QM=F(M);
  const p=F(N),v=F(N),q=F(N),y=F(N),Sx=F(N),f=F(M),s=F(M),own=F(M),move=F(L),xx=F(N),x1=F(N),ii=F(N),hh=F(M); let n=0,mineness=1,looks=0,size=0,pace=0,lived=0,went=true;
  const mv=(G,b,o)=>{for(let i=0,k=0;i<N;i++){let t=0;for(let j=0;j<N;j++)t+=G[k++]*b[j];o[i]=t}};
  (function born(){ const w0=1/Math.sqrt(N),eps=.3/N,b=F(N),g=F(N); for(let i=0;i<N;i++){x[i]=1e-3*nor();for(let j=0;j<N;j++)W[i*N+j]=(i===j?1:0)+w0*nor()}
    for(let t=0;t<160*N;t++){mv(W,x,b);for(let i=0;i<N;i++)b[i]=Math.tanh(b[i])+1e-6*(uni()-.5);g.fill(0);for(let i=0,k=0;i<N;i++){const c=b[i];for(let j=0;j<N;j++)g[j]+=c*W[k++]}for(let i=0,k=0;i<N;i++){const c=eps*b[i],d=1+eps*E;for(let j=0;j<N;j++,k++)W[k]=W[k]*d-c*g[j]}x.set(b)}
    let r=0;for(const w of W)r+=w*w;r=Math.sqrt(N/r);for(let k=0;k<N*N;k++)W[k]*=r;S.set(W);
    for(let m=0;m<M;m++){for(let j=0;j<N;j++)C[m*N+j]=nor();for(let o=0;o<m;o++){let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]*C[o*N+j];for(let j=0;j<N;j++)C[m*N+j]-=t*C[o*N+j]}let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]**2;t=1/Math.sqrt(t);for(let j=0;j<N;j++)C[m*N+j]*=t}
    for(let i=0;i<N;i++)P[i*N+i]=1/(1e-2*N*E); for(let i=0;i<LT;i++)Q[i*LT+i]=1e2 })();
  /* four limbs hang on bells, each with its own chord, some light and some heavy; two hang on nothing */
  function bells(){ const o=[]; for(let i=0;i<M;i++){const r=[0,1,2,3].map(nor);for(const c of o){let t=0;for(let j=0;j<M;j++)t+=r[j]*c[j];for(let j=0;j<M;j++)r[j]-=t*c[j]}const t=1/Math.hypot(...r);o.push(r.map(z=>z*t))}
    const to=[0,1,2,3,4,5];for(let l=L-1;l>0;l--){const k=Math.floor(uni()*(l+1));[to[l],to[k]]=[to[k],to[l]]} B.fill(0);for(let i=0;i<M;i++){const w=.6+uni();for(let m=0;m<M;m++)B[m*L+to[i]]=w*o[i][m]} }
  function solve(G){ for(let i=0;i<M;i++){let k=i;for(let j=i+1;j<M;j++)if(Math.abs(G[j][i])>Math.abs(G[k][i]))k=j;[G[i],G[k]]=[G[k],G[i]];const d=1/G[i][i];for(let j=i;j<=M;j++)G[i][j]*=d;for(let j=0;j<M;j++)if(j!==i){const c=G[j][i];for(let u=i;u<=M;u++)G[j][u]-=c*G[i][u]}} }
  /* out = T(W a), h = C out ; gives back [T,|a|2] */
  const ahead=(a,out,h)=>{ mv(W,a,out);let e=0,yy=0;for(let i=0;i<N;i++){e+=out[i]*out[i];yy+=a[i]*a[i]}const g=Math.sqrt((1+E)/(1+e/N));for(let i=0;i<N;i++)out[i]*=g;for(let m=0;m<M;m++){let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]*out[j];h[m]=t}return[g,yy] };
  /* how much time goes by: 1 when what is heard is as loud as the foretold, a half when it is a fifth as loud, 0 when nothing is heard */
  const timely=(ss,ff)=>ss*ss/(ss*ss+(KAPPA*ff)**2+1e-300),SURE=timely(1,1);
  /* a -> x + G ( c (a - C'h) + C's - x ) , c <= 1 as large as it can be with |c(..)| <= RHO |x| */
  const hear=(x0,a,h,yy,snd,G)=>{ for(let m=0;m<M;m++)for(let j=0;j<N;j++)a[j]-=C[m*N+j]*h[m];let e=0;for(let i=0;i<N;i++)e+=a[i]*a[i];const c=e>RHO*RHO*yy?RHO*Math.sqrt(yy/e):1;for(let i=0;i<N;i++)a[i]=(1-G)*x0[i]+G*c*a[i];for(let m=0;m<M;m++)for(let j=0;j<N;j++)a[j]+=C[m*N+j]*G*snd[m] };
  function learnt(g,u){ mv(P,x,q);let r=0;for(let j=0;j<N;j++)r+=q[j]*x[j];mv(S,x,Sx);v.fill(0);y.fill(0);let es=0;for(let m=0;m<M;m++){let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]*Sx[j];t=s[m]-g*t;es+=t*t;const e=s[m]-f[m];for(let j=0;j<N;j++){v[j]+=C[m*N+j]*e;y[j]+=C[m*N+j]*t}}
    const h=u/(1+es/M/E/TRUST),slow=h/(LAM+h*r),all=u*Math.max(QUICK,r/(1+r))/(r+1e-300),il=1+u*(1/LAM-1);
    for(let i=0,k=0;i<N;i++){const a=all*v[i],b=slow*y[i],c=slow*q[i];for(let j=0;j<N;j++,k++){const w=q[j];W[k]+=a*w;S[k]+=b*w;P[k]=(P[k]-c*w)*il}} }
  /* one look.  others: four numbers or null ; cut: {hand,teeth,toy,ear,old} */
  function look(others,cut={},learn=true){ looks++; const [g,y0]=ahead(x,p,f);
    if(cut.old){ size=pace=0;for(let i=0;i<N;i++){const z=p[i]+SPARK*3.4641016*(uni()-.5);pace+=(z-x[i])**2;x[i]=z;size+=z*z}size=Math.sqrt(size);pace=Math.sqrt(pace);return }                  /* the old loop: what it foretells goes straight back into it */
    A.copyWithin(L,0,LT-L);
    { let top=0,d=0;const e=[];for(let t=0;t<LAGS;t++){let c=0;for(let m=0;m<M;m++)for(let l=0;l<L;l++)c+=D[m*LT+t*L+l]**2;e.push(c);if(c>top)top=c}while(e[d]<.25*top)d++;
      hh.set(f);if(d){ii.set(p);let y1=y0;x1.set(x);for(let t=0;t<d;t++){xx.set(ii);hear(x1,xx,hh,y1,hh,SURE);x1.set(xx);y1=ahead(xx,ii,hh)[1]}}
      const part=mineness*mineness,R=[],G=[];for(let i=0;i<M;i++){R.push([]);for(let l=0;l<L;l++){let t=0;for(let j=0;j<LAGS;j++)t+=D[i*LT+j*L+l];R[i].push(t)}}
      for(let i=0;i<M;i++){G.push([]);for(let j=0;j<M;j++){let t=i===j?RIDGE:0;for(let l=0;l<L;l++)t+=R[i][l]*R[j][l];G[i].push(t)}G[i].push(part*hh[i])}solve(G);
      let aa=0;for(let l=0;l<L;l++){let t=0;for(let i=0;i<M;i++)t+=R[i][l]*G[i][M];A[l]=cut.teeth?0:t;aa+=A[l]**2}if(aa>STRONG*STRONG)for(let l=0;l<L;l++)A[l]*=STRONG/Math.sqrt(aa) }
    for(let l=0;l<L;l++){A[l]+=TREMBLE*nor();if(cut.hand)A[l]=0;move[l]=A[l]}
    let oo=0,yy=0,ss=0,use=0,d=0,ff=0;for(let m=0;m<M;m++){let t=0;if(!cut.toy)for(let l=0;l<L;l++)t+=B[m*L+l]*A[l];own[m]=t;s[m]=cut.ear?0:t+(others?others[m]:0);let c=0;for(let l=0;l<LT;l++)c+=D[m*LT+l]*A[l];QM[m]=s[m]-c;oo+=QM[m]**2;yy+=c*c;ss+=s[m]**2;ff+=f[m]**2}
    for(let i=0;i<LT;i++){let t=0;for(let j=0;j<LT;j++)t+=Q[i*LT+j]*A[j];z[i]=t;d+=t*A[i];use+=A[i]*A[i]}
    const u=oo/(oo+yy+WHISPER*WHISPER),G=timely(ss,ff);mineness=1-u;went=G>=.5;
    if(learn){ const rest=(1e-6+2*oo/M/(1-u))/(G+1e-12)+d;for(let m=0;m<M;m++)for(let l=0;l<LT;l++)D[m*LT+l]+=QM[m]*z[l]/rest;for(let i=0;i<LT;i++)for(let j=0;j<LT;j++)Q[i*LT+j]-=z[i]*z[j]/rest;for(let i=0;i<LT;i++)if(Q[i*LT+i]<1e2)Q[i*LT+i]+=G*WEAR*use*u;
      learnt(g,G*u*u);lived+=G;
      if(++n%64===0){const c=1-Math.pow(.5,lived/HALF);lived=0;for(let k=0;k<N*N;k++)W[k]-=c*(W[k]-S[k]);if(n%512===0)for(let i=0;i<N;i++)for(let j=0;j<i;j++){const t=.5*(P[i*N+j]+P[j*N+i]);P[i*N+j]=P[j*N+i]=t}} }
    hear(x,p,f,y0,s,G);size=pace=0;for(let i=0;i<N;i++){const z=p[i]+G*SPARK*3.4641016*(uni()-.5);pace+=(z-x[i])**2;x[i]=z;size+=z*z}size=Math.sqrt(size);pace=Math.sqrt(pace) }
  const wrong=()=>{let a=0,b=0;for(let m=0;m<M;m++)for(let l=0;l<L;l++){let u=0;for(let t=0;t<LAGS;t++)u+=D[m*LT+t*L+l];a+=(u-B[m*L+l])**2;b+=B[m*L+l]**2}return Math.sqrt(a/b)};
  bells();
  const all={W,S,P,C,x,D,Q,A,B};
  return {N,M,L,x,f,s,own,move,B,look,bells,wrong,uni,nor,get mineness(){return mineness},get looks(){return looks},get size(){return size},get pace(){return pace},get went(){return went},
    save:()=>({a:Object.fromEntries(Object.entries(all).map(([k,t])=>[k,Float64Array.from(t)])),v:[n,mineness,lived]}),
    load(o){for(const k in all)all[k].set(o.a[k]);[n,mineness,lived]=o.v}};
}
function Tune(uni,nor){ const q={f:[],c:[],d:[],p:0};for(let j=0;j<3;j++){q.f.push(2*Math.PI*Math.exp(Math.log(1/24)+uni()*Math.log(24/5)));q.c.push([0,1,2,3].map(nor));q.d.push([0,1,2,3].map(nor));for(let m=0;m<4;m++)q.p+=q.c[j][m]**2+q.d[j][m]**2}q.p=.5/Math.sqrt(q.p/8);
  const {f,c,d,p}=q; return {at(t,o){for(let m=0;m<4;m++)o[m]=0;for(let j=0;j<3;j++){const A=Math.cos(f[j]*t)*p,B=Math.sin(f[j]*t)*p;for(let m=0;m<4;m++)o[m]+=c[j][m]*A+d[j][m]*B}return o}} }
if(typeof module!=='undefined')module.exports={Howl,Tune};
