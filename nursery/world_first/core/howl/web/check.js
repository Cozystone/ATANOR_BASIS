// Does the browser's howl do what the C howl does?   node check.js BIRTHS
const {Howl,Tune}=require('./howl_engine.js'); const K=+(process.argv[2]||8),med=a=>[...a].sort((p,q)=>p-q)[a.length>>1],R={}; const put=(k,v)=>(R[k]=R[k]||[]).push(v); let t0=Date.now(),looks=0,over=-9;
for(let k=0;k<K;k++){ const b=Howl(1000+k*77),o=new Float64Array(4),u=new Float64Array(4);
  const nx=()=>Math.hypot(...b.x),nm=v=>Math.hypot(...v),step=(oth,cut)=>{const a=nx();b.look(oth,cut);looks++;const ss=nm(b.s)**2,ff=nm(b.f)**2,G=ss*ss/(ss*ss+(.04*ff)**2+1e-300),e=nx()-Math.sqrt((1-G)*a*a+G*(.9604*a*a+ss))-1e-3*1.7320508075688773*8;if(e>over)over=e};
  const like=(q,t,n)=>{let X=0,Y=0,Z=0;for(let g=0;g<n;g++){step(null);q.at(t+g,u);for(let m=0;m<4;m++){X+=b.s[m]*u[m];Y+=b.s[m]**2;Z+=u[m]**2}}return X/Math.sqrt(Y*Z)};
  for(let i=0;i<910;i++)step(null);put('teeth',b.wrong());
  const q=Tune(b.uni,b.nor);let own=0,c=0;for(let i=0;i<1400;i++){step(q.at(i,o));if(i>100){for(let m=0;m<4;m++)own+=b.own[m]**2;c++}}put('rests',Math.sqrt(own/c));put('teeth after a song',b.wrong());
  const S=b.save();put('on10',like(q,1400,76));put('on30',like(q,1476,151));put('on60',like(q,1627,228));
  b.load(S);for(let i=0;i<150;i++)step(null);const T=b.save();let s0=0;for(let i=0;i<76;i++){step(null);s0+=b.pace/76}
  for(const c of['hand','teeth','toy','ear']){b.load(T);let z=0;for(let i=0;i<227;i++){step(null,{[c]:1});if(i<76)z+=b.pace/76}put('walk, 10 s after cut '+c,z/s0);if(c==='hand'){for(let i=227;i<455;i++)step(null,{hand:1});{const now=b.save(),w=[];b.load(T);for(let i=0;i<76;i++){step(null);w.push(Float64Array.from(b.s))}b.load(now);let X=0,Y=0,Z=0;for(let i=0;i<76;i++){step(null);for(let m=0;m<4;m++){X+=b.s[m]*w[i][m];Y+=b.s[m]**2;Z+=w[i][m]**2}}put('same place after a minute',X/Math.sqrt(Y*Z));b.load(now)}let y=0;for(let i=0;i<455;i++){step(null);if(i>=395)y+=nm(b.own)**2/60}put('again after a minute',Math.sqrt(y))}}
  b.load(T);{let y=0;for(let i=0;i<4545;i++){step(null);if(i>=4485)y+=nm(b.own)**2/60}put('alone 10 min',Math.sqrt(y))}
  b.load(T);b.bells();let n=0;while(n<9000){step(null);n++;if(b.wrong()<.05)break}put('new bells, seconds',n*.132);
}
for(const k in R)console.log(k.padEnd(24),'median',med(R[k]).toFixed(3),'lowest',Math.min(...R[k]).toFixed(3),'highest',Math.max(...R[k]).toFixed(3)); console.log('over',over.toExponential(2),'|',((Date.now()-t0)*1000/looks).toFixed(0),'microseconds a look, births included');
