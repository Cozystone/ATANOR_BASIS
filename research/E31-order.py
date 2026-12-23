import sys
u=list(map(int,sys.argv[1].split(','))); tag=sys.argv[2]; ss=sys.argv[3].split(','); R='ADGHKNPR'; L=[]; prev={s:'' for s in ss}
for i,(k,n) in enumerate(zip(('Hl','Hg','Hh',R),u)):
    for s in ss: L.append(f'{tag}{i+1} corr {s} {n} {k} 99999 .3 {prev[s]}'.strip()); prev[s]=f'inf{tag}{i+1}-corr_{k}_{s}:0'
    if i==0: L+= [f'{tag.replace("order","plain")} corr {s} {sum(u)} {R} 99999 .3' for s in ss]
print('\n'.join(L))
