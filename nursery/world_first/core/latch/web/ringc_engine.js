/* The ring with the cut, for a browser.  The same law as loop5.h and ringc.h (12-29 17:07): 64 cells, 4 voices, 6 limbs, teeth that know the last 8 looks. */
function Ring(seed=1){
  const N=64,M=4,L=6,LAGS=8,LT=L*LAGS,LAM=1-1e-5,EPS=1e-3,E=.25,SPARK=1e-3,HALF=1e4,QUICK=.05,TRUST=1e-4,TREMBLE=.03,THETA=.1,RIDGE=1e-3,WEAR=1e-5,STRONG=2,RHO=.98,TAU=2*Math.PI;
  let s32=seed>>>0||1; const uni=()=>{s32=(s32+0x6D2B79F5)|0;let t=Math.imul(s32^s32>>>15,1|s32);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
  const nor=()=>Math.sqrt(-2*Math.log(uni()+1e-300))*Math.cos(TAU*uni()), F=n=>new Float64Array(n);
  const W=F(N*N),S=F(N*N),P=F(N*N),C=F(M*N),x=F(N),D=F(M*LT),Q=F(LT*LT),A=F(LT),X=F(LT),B=F(M*L),z=F(LT);
  const p=F(N),v=F(N),q=F(N),y=F(N),Sx=F(N),f=F(M),s=F(M),h=F(M),own=F(M),move=F(L); let n=0,nz=1e-3,O=0,mine=true,wait=-1,still=0,passed=false,looks=0,teeth=0,size=0;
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
  const foresee=()=>{ mv(W,x,p);let e=0;for(let i=0;i<N;i++)e+=p[i]*p[i];const g=Math.sqrt((1+E)/(1+e/N));for(let i=0;i<N;i++)p[i]*=g;return g };
  /* the inside takes what was heard; learn = the wires change too */
  function take(g,heard,learn){ v.fill(0); if(heard){ for(let m=0;m<M;m++){let t=heard[m];for(let j=0;j<N;j++)t-=C[m*N+j]*p[j];for(let j=0;j<N;j++)v[j]+=C[m*N+j]*t}
      if(learn){ mv(S,x,Sx);y.fill(0);let es=0;for(let m=0;m<M;m++){let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]*Sx[j];t=heard[m]-g*t;es+=t*t;for(let j=0;j<N;j++)y[j]+=C[m*N+j]*t}
        mv(P,x,q);let r=0;for(let j=0;j<N;j++)r+=q[j]*x[j];const hh=1/(1+es/M/E/TRUST),slow=hh/(LAM+hh*r),all=Math.max(QUICK,r/(1+r))/(r+1e-300);
        for(let i=0,k=0;i<N;i++){const a=all*v[i],b=slow*y[i],c=slow*q[i];for(let j=0;j<N;j++,k++){const u=q[j];W[k]+=a*u;S[k]+=b*u;P[k]=(P[k]-c*u)/LAM}} } }
    if(learn&&++n%64===0){const c=1-Math.pow(.5,64/HALF);for(let k=0;k<N*N;k++)W[k]-=c*(W[k]-S[k]);if(n%512===0)for(let i=0;i<N;i++)for(let j=0;j<i;j++){const t=.5*(P[i*N+j]+P[j*N+i]);P[i*N+j]=P[j*N+i]=t}}
    for(let i=0;i<N;i++)x[i]=p[i]+v[i]+SPARK*3.4641016*(uni()-.5) }
  /* one look.  others: four numbers or null ; cut: {hand,teeth,toy,ear,old} ; returns true when the tooth passed */
  function look(others,cut={}){ looks++; const g=foresee();let ff=0;for(let m=0;m<M;m++){let t=0;for(let j=0;j<N;j++)t+=C[m*N+j]*p[j];f[m]=t;ff+=t*t}
    if(cut.old){ take(g,null,false); teeth++; return passed=true }
    A.copyWithin(L,0,LT-L);X.copyWithin(L,0,LT-L);for(let l=0;l<L;l++)A[l]=X[l]=0;
    if(still<LAGS)still++;if(wait>=0&&++wait>=LAGS)wait=-1;
    if(mine&&wait<0){ wait=still=0;const e=[];let top=0,d=0;for(let t=0;t<LAGS;t++){let c=0;for(let m=0;m<M;m++)for(let l=0;l<L;l++)c+=D[m*LT+t*L+l]**2;e.push(c);if(c>top)top=c}while(e[d]<.25*top)d++;
      const G=[];for(let i=0;i<M;i++){G.push([]);for(let j=0;j<M;j++){let t=i===j?RIDGE:0;for(let l=0;l<L;l++)t+=D[i*LT+d*L+l]*D[j*LT+d*L+l];G[i].push(t)}let tail=0;for(let t=d+1;t<LAGS;t++)for(let l=0;l<L;l++)tail+=D[i*LT+t*L+l]*A[(t-d)*L+l];G[i].push(f[i]-tail)}solve(G);
      let aa=0;for(let l=0;l<L;l++){let t=0;for(let i=0;i<M;i++)t+=D[i*LT+d*L+l]*G[i][M];A[l]=cut.teeth?0:t;aa+=A[l]**2}if(aa>STRONG*STRONG)for(let l=0;l<L;l++)A[l]*=STRONG/Math.sqrt(aa) }
    const me=mine;for(let l=0;l<L;l++){X[l]=me?TREMBLE*nor():0;A[l]+=X[l];if(cut.hand)A[l]=X[l]=0;move[l]=A[l]}
    let oo=0,ss=0;const w=[];for(let m=0;m<M;m++){let t=0;if(!cut.toy)for(let l=0;l<L;l++)t+=B[m*L+l]*A[l];own[m]=t;s[m]=cut.ear?0:t+(others?others[m]:0)+(cut.hiss?cut.hiss*nor():0);let c=0,u=0;for(let l=0;l<LT;l++){c+=D[m*LT+l]*A[l];u+=D[m*LT+l]*X[l]}w.push(s[m]-c);h[m]=s[m]-u;oo+=w[m]**2;ss+=s[m]**2}
    /* the catch: is this the sound of its last stroke?  (somebody else's turn: is there anything to follow?) */
    let back;if(me){ const c=[];for(let l=0;l<L;l++)c.push(A[wait*L+l]-X[wait*L+l]);let e=[0,0,0,0],top=0,rr=0,miss=0;for(let t=0;t<LAGS;t++){const u=[];let y=0;for(let m=0;m<M;m++){let a=0;for(let l=0;l<L;l++)a+=D[m*LT+t*L+l]*c[l];u.push(a);y+=a*a}if(y>top){top=y;e=u}}
      for(let m=0;m<M;m++){let a=w[m];for(let l=0;l<L;l++)a+=D[m*LT+wait*L+l]*c[l];rr+=a*a;miss+=(a-e[m])**2}back=ss>0&&rr>2*miss } else back=ss>=THETA*Math.min(ff,M*E);
    O+=.3*(Math.min(oo,ss)-O);mine=O<THETA*M*E; const world=still>=LAGS;
    if(me&&ss>0){ let d=0;for(let i=0;i<LT;i++){let t=0;for(let j=0;j<LT;j++)t+=Q[i*LT+j]*A[j];z[i]=t;d+=t*A[i]}const c=1/(nz+oo/M+d);for(let m=0;m<M;m++)for(let l=0;l<LT;l++)D[m*LT+l]+=w[m]*z[l]*c;for(let i=0;i<LT;i++)for(let j=0;j<LT;j++)Q[i*LT+j]-=z[i]*z[j]*c;for(let i=0;i<LT;i++)if(Q[i*LT+i]<1e2)Q[i*LT+i]+=WEAR;if(mine)nz+=.02*(oo/M+1e-6-nz) }
    if(!back&&!world)return passed=false;
    /* a tooth passes.  Somebody else sings: the inside learns.  Its own turn: it learns nothing new, its quick part settles toward its slow part */
    /* the cut: in its own turn, what no sound has renewed may be at most .98 as large as the inside was */
    let y0=0,z0=0;const walk=F(N);for(let j=0;j<N;j++){y0+=x[j]*x[j];let t=p[j];if(back)for(let m=0;m<M;m++)t-=C[m*N+j]*f[m];walk[j]=t;z0+=t*t}const cc=me&&z0>RHO*RHO*y0?RHO*Math.sqrt(y0/z0):1;
    if(back&&world)take(g,h,true); else { take(g,back?h:null,false); if(++n%64===0){const c=1-Math.pow(.5,64/HALF);for(let k=0;k<N*N;k++)W[k]-=c*(W[k]-S[k])} }
    if(cc<1)for(let j=0;j<N;j++)x[j]+=(cc-1)*walk[j]; size=0;for(let j=0;j<N;j++)size+=x[j]*x[j];size=Math.sqrt(size);
    if(back)wait=-1; teeth++; return passed=true }
  const wrong=()=>{let a=0,b=0;for(let m=0;m<M;m++)for(let l=0;l<L;l++){let u=0;for(let t=0;t<LAGS;t++)u+=D[m*LT+t*L+l];a+=(u-B[m*L+l])**2;b+=B[m*L+l]**2}return Math.sqrt(a/b)};
  bells();
  const all={W,S,P,C,x,D,Q,A,X,B};
  return {N,M,L,x,f,s,own,move,B,look,bells,wrong,uni,nor,get mine(){return mine},get passed(){return passed},get teeth(){return teeth},set teeth(t){teeth=t},get looks(){return looks},get size(){return size},
    save:()=>({a:Object.fromEntries(Object.entries(all).map(([k,t])=>[k,Float64Array.from(t)])),v:[n,nz,O,mine,wait,still]}),
    load(o){for(const k in all)all[k].set(o.a[k]);[n,nz,O,mine,wait,still]=o.v}};
}
function Tune(uni,nor){ const q={f:[],c:[],d:[],p:0};for(let j=0;j<3;j++){q.f.push(2*Math.PI*Math.exp(Math.log(1/24)+uni()*Math.log(24/5)));q.c.push([0,1,2,3].map(nor));q.d.push([0,1,2,3].map(nor));for(let m=0;m<4;m++)q.p+=q.c[j][m]**2+q.d[j][m]**2}q.p=.5/Math.sqrt(q.p/8);
  const {f,c,d,p}=q; return {at(t,o){for(let m=0;m<4;m++)o[m]=0;for(let j=0;j<3;j++){const A=Math.cos(f[j]*t)*p,B=Math.sin(f[j]*t)*p;for(let m=0;m<4;m++)o[m]+=c[j][m]*A+d[j][m]*B}return o}} }
if(typeof module!=='undefined')module.exports={Ring,Tune};
