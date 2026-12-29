// is the slower re-cutting in the browser a fault of the port, or only another way of changing the bells?   (C moves every bell one limb on; the page draws new ones)
const {Ring,Tune}=require('./ring_engine.js'); const med=a=>[...a].sort((p,q)=>p-q)[a.length>>1],R={shift:[],fresh:[]};
for(let k=0;k<24;k++){ const b=Ring(5000+k*77),o=new Float64Array(4); for(let i=0;i<910;i++)b.look(null); const q=Tune(b.uni,b.nor); for(let i=0;i<1400;i++)b.look(q.at(i,o)); for(let i=0;i<150;i++)b.look(null); const T=b.save();
  for(const how of['shift','fresh']){ b.load(T); if(how==='shift'){const S=Float64Array.from(b.B);for(let m=0;m<4;m++)for(let l=0;l<6;l++)b.B[m*6+l]=S[m*6+(l+1)%6]}else b.bells(); let c=0;while(c<12000){b.look(null);c++;if(b.wrong()<.05&&b.mine)break}R[how].push(c*.132/60) } }
for(const h in R)console.log(h,'minutes: median',med(R[h]).toFixed(1),'fastest',Math.min(...R[h]).toFixed(1),'slowest',Math.max(...R[h]).toFixed(1));
