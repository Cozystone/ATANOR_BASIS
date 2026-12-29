// Does the browser's ring do what the C ring does?   node check.js BIRTHS
const {Ring,Tune}=require('./ringc_engine.js'); const K=+(process.argv[2]||8),med=a=>[...a].sort((p,q)=>p-q)[a.length>>1],R={}; const put=(k,v)=>(R[k]=R[k]||[]).push(v); let t0=Date.now(),looks=0;
for(let k=0;k<K;k++){ const b=Ring(1000+k*77),o=new Float64Array(4),u=new Float64Array(4); const like=(e,q,t,n)=>{let X=0,Y=0,Z=0,g=0;for(let i=0;i<20*n&&g<n;i++){looks++;const turn=b.mine;if(b.look(null)){q.at(t+g,u);if(turn)for(let m=0;m<4;m++){X+=b.s[m]*u[m];Y+=b.s[m]**2;Z+=u[m]**2}g++}}return X/Math.sqrt(Y*Z)};
  let p=0;for(let i=0;i<910;i++)p+=b.look(null);put('pass',p/910);put('teeth',b.wrong());
  const q=Tune(b.uni,b.nor);let own=0,oth=0;for(let i=0;i<1400;i++){b.look(q.at(i,o));if(i>100)for(let m=0;m<4;m++){own+=b.own[m]**2;oth+=o[m]**2}}put('rests',Math.sqrt(own/oth));
  const S=b.save();put('on10',like(b,q,1400,76));put('on30',like(b,q,1476,151));
  const travel=(cut,n)=>{let d=0;for(let i=0;i<n;i++){const y=Float64Array.from(b.x);b.look(null,cut);looks++;let e=0;for(let j=0;j<64;j++)e+=(b.x[j]-y[j])**2;d+=Math.sqrt(e)}return d};
  b.load(S);for(let i=0;i<150;i++)b.look(null);const T=b.save(),run=travel({},455);
  for(const c of['hand','teeth','toy','ear','old']){b.load(T);put('cut '+c,travel({[c]:1},455)/run)}for(const z of[.06,.08,.1]){b.load(T);travel({hiss:z},300);put('hand held in a hiss of '+z,travel({hand:1,hiss:z},455)/run);b.load(T);travel({hiss:z},300);const n=b.teeth;travel({hiss:z},455);put('steps in a hiss of '+z,(b.teeth-n)/455)}
  { b.load(S);let e=0,d=0;for(let i=0;i<27273;i++){const y=Float64Array.from(b.x);b.look(null);looks++;if(i>=27273-455){for(let m=0;m<4;m++)e+=b.own[m]**2;let u=0;for(let j=0;j<64;j++)u+=(b.x[j]-y[j])**2;d+=Math.sqrt(u)}}put('own sound after an hour',Math.sqrt(e/455));put('travel after an hour',d/run) }
  const seq=()=>{const a=[];for(let i=0;i<2000&&a.length<76;i++)if(b.look(null))a.push(Float64Array.from(b.s));return a}; b.load(T);const ref=seq();b.load(T);travel({hand:1},4545);const w=seq();let X=0,Y=0,Z=0;for(let i=0;i<76;i++)for(let m=0;m<4;m++){X+=ref[i][m]*w[i][m];Y+=ref[i][m]**2;Z+=w[i][m]**2}put('held 10 min',X/Math.sqrt(Y*Z));
  b.load(T);b.bells();let c=0;while(c<9000){b.look(null);c++;if(b.wrong()<.05&&b.mine)break}put('new bells, minutes',c*.132/60);
}
for(const k in R)console.log(k.padEnd(20),'median',med(R[k]).toFixed(3),'lowest',Math.min(...R[k]).toFixed(3),'highest',Math.max(...R[k]).toFixed(3)); console.log(((Date.now()-t0)*1000/looks).toFixed(0),'microseconds a look, births included');
