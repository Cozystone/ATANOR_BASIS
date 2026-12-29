// after a night of 8 hours: does it go to yesterday's limb, and which tunes are left?   node night.js LIVES FEEL
const {Living,Tune}=require('./engine.js'); const K=+(process.argv[2]||16),FE=+(process.argv[3]||.1); const o=new Float64Array(4);
let same=[0,0],born=[0,0],times={},t1=0,n1=0; const hear=[1,2,4,8];
for(let k=0;k<K;k++){ const L=Living(64,900+k*37,FE,1),tie=k%3; const share=n=>{const A=[0,0,0];for(let i=0;i<n;i++){L.look(null,tie);for(let l=0;l<3;l++)A[l]+=L.moved[l]}return[A[tie]/(A[0]+A[1]+A[2]),A[tie]===Math.max(...A)?1:0]};
  const b=share(152);born[0]+=b[0]/K;born[1]+=b[1]/K; const T=hear.map(()=>Tune(L.uni,L.nor)); const plan=[];hear.forEach((h,i)=>{for(let j=0;j<h;j++)plan.push([L.uni(),i])});plan.sort((a,b)=>a[0]-b[0]);
  for(const [,i] of plan){const t0=1e4*L.uni();for(let t=0;t<1400;t++)L.look(T[i].at(t0+t,o),-1);for(let t=0;t<1800;t++)L.look(null,tie)} for(let i=0;i<9000;i++)L.look(null,tie);
  const ask=i=>{const t0=1e4*L.uni();for(let t=0;t<92;t++)L.look(T[i].at(t0+t,o),-1,2,false);let a=0,b=0,c=0;for(let t=92;t<138;t++){L.look(null,-1,2,false);T[i].at(t0+t,o);for(let m=0;m<4;m++){a+=L.said[m]*o[m];b+=L.said[m]**2;c+=o[m]**2}}return a/Math.sqrt(b*c)};
  const ev=hear.map((h,i)=>ask(i)); const t0=Date.now();for(let i=0;i<218182;i++)L.sleep();t1+=Date.now()-t0;n1+=218182; const s=share(152);same[0]+=s[0]/K;same[1]+=s[1]/K; const mo=hear.map((h,i)=>ask(i)); hear.forEach((h,i)=>{(times[h]=times[h]||[]).push([ev[i],mo[i]])}) }
console.log(`feel ${FE}, ${K} lives | tied limb in the first 20 s: newborn ${born[0].toFixed(2)} most ${(100*born[1]).toFixed(0)}% ; the morning after ${same[0].toFixed(2)} most ${(100*same[1]).toFixed(0)}% | a night takes ${(t1/K/1000).toFixed(1)} s`);
for(const h of hear){const v=times[h];console.log(`  heard ${h} times: evening ${(v.reduce((a,b)=>a+b[0],0)/K).toFixed(2)}, morning ${(v.reduce((a,b)=>a+b[1],0)/K).toFixed(2)}`)}
