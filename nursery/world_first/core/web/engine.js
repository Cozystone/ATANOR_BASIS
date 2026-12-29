/* The living loop with its small body, for a browser.  The same law as loop6.h and whole.c (N cells; senses: 4 of a tune, 6 limb cells, 1 answer of the world). */
/* tables: 1 = one table of sureness (the law of the exams) ; 3 = one for each organ */
function Living(N=64,seed=1,FEEL=.1,tables=1,kept=false){
  const M=11,ORG=tables===1?[0,0,0,0,0,0,0,0,0,0,0]:[0,0,0,0,1,1,1,1,1,1,2],LAM=1-1e-5,EPS=1e-3,E=.25,SPARK=1e-3,HALF=1e4,QUICK=.05,TRUST=1e-4,E6=.04,TAU=2*Math.PI;
  let s32=seed>>>0||1; const uni=()=>{s32=(s32+0x6D2B79F5)|0;let t=Math.imul(s32^s32>>>15,1|s32);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
  const nor=()=>Math.sqrt(-2*Math.log(uni()+1e-300))*Math.cos(TAU*uni());
  const W=new Float64Array(N*N),S=new Float64Array(N*N),P=Array.from({length:tables},()=>new Float64Array(N*N)),C=Array.from({length:M},()=>new Float64Array(N)),x=new Float64Array(N);
  const a=new Float64Array(N),v=new Float64Array(N),q=new Float64Array(N),y=new Float64Array(N),u=new Float64Array(N),Sx=new Float64Array(N),s=new Float64Array(M),said=new Float64Array(M),push=new Float64Array(6),was=new Float64Array(5); let n=0,looks=0,heard=false;
  const mv=(A,b,o)=>{for(let i=0,k=0;i<N;i++){let t=0;for(let j=0;j<N;j++)t+=A[k++]*b[j];o[i]=t}},dot=(p,r)=>{let t=0;for(let j=0;j<N;j++)t+=p[j]*r[j];return t};
  /* before birth: the bare core turns until it is a loop that neither fades nor burns */
  if(!kept)(function born(){ const w0=1/Math.sqrt(N),eps=.3/N,b=new Float64Array(N),z=new Float64Array(N); for(let i=0;i<N;i++){x[i]=1e-3*nor();for(let j=0;j<N;j++)W[i*N+j]=(i===j?1:0)+w0*nor()}
    for(let t=0;t<160*N;t++){mv(W,x,b);for(let i=0;i<N;i++)b[i]=Math.tanh(b[i])+1e-6*(uni()-.5);z.fill(0);for(let i=0,k=0;i<N;i++){const c=b[i];for(let j=0;j<N;j++)z[j]+=c*W[k++]}for(let i=0,k=0;i<N;i++){const c=eps*b[i],d=1+eps*E;for(let j=0;j<N;j++,k++)W[k]=W[k]*d-c*z[j]}x.set(b)}
    let f=0;for(const w of W)f+=w*w;f=Math.sqrt(N/f);for(let k=0;k<N*N;k++)W[k]*=f;S.set(W);
    for(let m=0;m<M;m++){const c=C[m];for(let j=0;j<N;j++)c[j]=nor();for(let o=0;o<m;o++){const t=dot(c,C[o]);for(let j=0;j<N;j++)c[j]-=t*C[o][j]}const t=1/Math.sqrt(dot(c,c));for(let j=0;j<N;j++)c[j]*=t}
    for(const p of P)for(let i=0;i<N;i++)p[i*N+i]=1/(1e-2*N*E) })();
  /* the body: three limbs, each with its own uneven rhythm, one shared level */
  const R=new Float64Array(36),lim=new Float64Array(6),pos=new Float64Array(3),moved=new Float64Array(3); const per=()=>TAU/Math.exp(Math.log(8)+uni()*Math.log(20/8));
  for(let l=0;l<3;l++){const h=per(),z=1.1,i=2*l;R[i*6+i]=R[(i+1)*6+i+1]=z*Math.cos(h);R[i*6+i+1]=-z*Math.sin(h);R[(i+1)*6+i]=z*Math.sin(h)} for(let i=0;i<6;i++){lim[i]=.3*nor();for(let j=0;j<6;j++)R[i*6+j]+=.02*nor()}
  let om=per(),th=0,ve=0; const ze=.05; const b6=new Float64Array(6);
  function body(tie,shove){ let e=0; for(let c=0;c<6;c++){let t=push[c]+(shove?shove[c]:0);for(let j=0;j<6;j++)t+=R[c*6+j]*lim[j];b6[c]=Math.tanh(t)+.005*nor();e+=b6[c]*b6[c]}
    for(let l=0;l<3;l++){const h=.9*nor(),p=b6[2*l],t=b6[2*l+1];b6[2*l]=Math.cos(h)*p-Math.sin(h)*t;b6[2*l+1]=Math.sin(h)*p+Math.cos(h)*t}
    const up=1+Math.max(-.1,.01*(1-e/6/E6));for(let k=0;k<36;k++)R[k]*=up;
    let f=.02*nor();for(let l=0;l<3;l++){const d=.5*(lim[2*l]-pos[l]);pos[l]+=d;moved[l]=Math.abs(d);if(l===tie)f+=d}lim.set(b6);
    for(let k=0;k<4;k++){ve+=.25*(-om*om*th-2*ze*om*ve+f);th+=.25*ve}return Math.tanh(2*ve) }
  /* one look.  ear: four numbers or null ; tie: 0..2, or -1 when nothing hangs there ; back: strength of the way back */
  function look(ear,tie,back=2,learn=true){
    push.fill(0); if(back>0&&(was[4]||heard)){ y.fill(0);u.fill(0); for(let m=0;m<5;m++){const z=was[m],c=C[m<4?m:10];if(z)for(let j=0;j<N;j++)u[j]+=c[j]*z} for(let i=0,k=0;i<N;i++){const t=u[i];for(let j=0;j<N;j++)y[j]+=t*W[k++]} for(let i=0;i<6;i++)push[i]=back*dot(y,C[4+i]) }   /* what came from outside runs back along the loop's own wires */
    s.fill(0); const sw=body(tie); if(ear)for(let m=0;m<4;m++)s[m]=ear[m]; for(let i=0;i<6;i++)s[4+i]=lim[i]/.2*FEEL; s[10]=sw; for(let m=0;m<4;m++)was[m]=ear?ear[m]:0; was[4]=tie>=0?sw:0; heard=!!ear; const open=m=>m<4?!!ear:m<10?true:tie>=0;
    mv(W,x,a);let e=0;for(let i=0;i<N;i++)e+=a[i]*a[i];const g=Math.sqrt((1+E)/(1+e/N));for(let i=0;i<N;i++)a[i]*=g; for(let m=0;m<M;m++)said[m]=dot(C[m],a);
    v.fill(0);for(let m=0;m<M;m++)if(open(m)){const t=s[m]-said[m],c=C[m];for(let j=0;j<N;j++)v[j]+=c[j]*t}
    if(learn){ mv(S,x,Sx); for(let o=0;o<tables;o++){ y.fill(0);u.fill(0);let es=0,c1=0; for(let m=0;m<M;m++)if(ORG[m]===o&&open(m)){const c=C[m],t=s[m]-g*dot(c,Sx),t2=s[m]-said[m];es+=t*t;c1++;for(let j=0;j<N;j++){y[j]+=c[j]*t;u[j]+=c[j]*t2}} if(!c1)continue;
        const p=P[o];mv(p,x,q);const r=dot(q,x),h=1/(1+es/c1/E/TRUST),slow=h/(LAM+h*r),all=Math.max(QUICK,r/(1+r))/(r+1e-300);
        for(let i=0,k=0;i<N;i++){const A=all*u[i],B=slow*y[i],D=slow*q[i];for(let j=0;j<N;j++,k++){const z=q[j];W[k]+=A*z;S[k]+=B*z;p[k]=(p[k]-D*z)/LAM}} }
      if(++n%64===0){const z=1-Math.pow(.5,64/HALF);for(let k=0;k<N*N;k++)W[k]-=z*(W[k]-S[k])} if(n%512===0)for(const p of P)for(let i=0;i<N;i++)for(let j=0;j<i;j++){const t=.5*(p[i*N+j]+p[j*N+i]);p[i*N+j]=p[j*N+i]=t} }
    for(let i=0;i<N;i++)x[i]=a[i]+v[i]+SPARK*3.4641016*(uni()-.5); looks++; return sw }
  /* asleep: every lid shut, the body limp */
  function sleep(){ mv(W,x,a);let e=0;for(let i=0;i<N;i++)e+=a[i]*a[i];const g=Math.sqrt((1+E)/(1+e/N));e*=g*g;const t=1+EPS*Math.max(-1,1-e/(N*E));for(let k=0;k<N*N;k++){W[k]*=t;S[k]*=t}for(let i=0;i<N;i++)x[i]=a[i]*g+SPARK*3.4641016*(uni()-.5);if(++n%64===0){const z=1-Math.pow(.5,64/HALF);for(let k=0;k<N*N;k++)W[k]-=z*(W[k]-S[k])}looks++ }
  const level=()=>dot(x,x)/N;
  return {N,W,S,P,C,x,R,lim,pos,moved,said,s,look,sleep,level,uni,nor,get looks(){return looks},set looks(z){looks=z},get n(){return n},set n(z){n=z},get om(){return om},set om(z){om=z},get swing(){return ve},get angle(){return th},set angle(z){th=z},set swing(z){ve=z}};
}
function Tune(uni,nor,q){ if(!q){q={f:[],c:[],d:[],p:0};for(let j=0;j<3;j++){q.f.push(2*Math.PI*Math.exp(Math.log(1/24)+uni()*Math.log(24/5)));q.c.push([0,1,2,3].map(nor));q.d.push([0,1,2,3].map(nor));for(let m=0;m<4;m++)q.p+=q.c[j][m]**2+q.d[j][m]**2}q.p=.5/Math.sqrt(q.p/8)}
  const {f,c,d,p}=q; return {f,c,d,p,at(t,o){for(let m=0;m<4;m++)o[m]=0;for(let j=0;j<3;j++){const A=Math.cos(f[j]*t)*p,B=Math.sin(f[j]*t)*p;for(let m=0;m<4;m++)o[m]+=c[j][m]*A+d[j][m]*B}return o}} }
if(typeof module!=='undefined')module.exports={Living,Tune};
