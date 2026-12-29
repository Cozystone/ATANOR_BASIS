// Does the browser's loop do what the C loop does?   node check.js LIVES N FEEL TABLES
const {Living,Tune}=require('./engine.js'); const K=+(process.argv[2]||6),NN=+(process.argv[3]||64),FE=+(process.argv[4]||.1),TB=+(process.argv[5]||1); let find=[0,0,0],twin=0,like=0,newborn=0,t0=Date.now(),looks=0,lo=9,hi=0,after=0;
for(let k=0;k<K;k++){
  const L=Living(NN,1000+k*77,FE,TB),o=new Float64Array(4); let ear=null; const ties=[0,1,2].map(i=>(i+k)%3);
  for(let ph=0;ph<3;ph++){ const A=[0,0,0]; for(let i=0;i<1350;i++){L.look(null,ties[ph]);looks++;if(i>=900)for(let l=0;l<3;l++)A[l]+=L.moved[l];const e=L.level();lo=Math.min(lo,e);hi=Math.max(hi,e)} if(A[ties[ph]]===Math.max(...A))find[ph]++ }
  const T=Tune(L.uni,L.nor); const ask=()=>{let a=0,b=0,c=0;for(let t=0;t<46;t++){L.look(null,ties[2]);T.at(9000+t,o);for(let m=0;m<4;m++){a+=L.said[m]*o[m];b+=L.said[m]**2;c+=o[m]**2}}return a/Math.sqrt(b*c)};
  for(let t=0;t<92;t++)L.look(T.at(9000-92+t,o),ties[2]); newborn+=ask()/K;
  for(let t=0;t<1400;t++){L.look(T.at(t,o),ties[2]);looks++} for(let t=0;t<92;t++)L.look(T.at(9000-92+t,o),ties[2]); like+=ask()/K;
  const A=[0,0,0]; for(let i=0;i<450;i++){L.look(null,ties[2]);for(let l=0;l<3;l++)A[l]+=L.moved[l]} if(A[ties[2]]===Math.max(...A))after++;
}
console.log(`N ${NN} feel ${FE} tables ${TB}: ${K} lives: tied limb most moved ${find.map(z=>z+'/'+K).join(' ')}, after the tune ${after}/${K} | a tune after 3 minutes: ${like.toFixed(2)} (before learning it ${newborn.toFixed(2)}) | level ${lo.toFixed(2)}..${hi.toFixed(2)} | ${((Date.now()-t0)*1000/looks).toFixed(0)} microseconds a look`);
