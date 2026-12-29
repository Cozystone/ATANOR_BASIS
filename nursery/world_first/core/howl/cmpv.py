import numpy as np,sys
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        if int(p[0])>2024: continue
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    return R
V=[('howl','h_wires.txt','h_ill.txt','hp_wires.txt'),('ring','../gear/i_wires.txt','../gear/ii_wires.txt',None)]+[(n,'t_r_%s.txt'%n,'t_i_%s.txt'%n,'t_p_%s.txt'%n) for n in sys.argv[1:]]
D=[]
for _,a,b,c in V:
    d={}
    for f in(a,b,c):
        if f:
            try: d.update(T(f))
            except Exception as e: print(f,e)
    D.append(d)
print('%-18s'%''+''.join('%10s'%v[0] for v in V))
for k in 'on10 on30 on60 held strikeout_size toyaway earstop hold76 hold455 newbells rests restsnew startsafter lead minuslead uneven5_play uneven5_pass uneven20_play uneven20_pass uneven50_play uneven50_pass sudden1_like sudden2_like clap intime gap1 gap3 hiss3_held hiss6_held hiss10_held hissborn3_play hissborn6_play hissborn10_play hissborn6_knows later1_knows later3_knows own_1min own_10min own_1h again_1min held_size over'.split():
    print('%-18s'%k+''.join('%10.3f'%np.median(d[k]) if k in d else '%10s'%'-' for d in D))
for k,f in(('again_1min',min),('own_1h',min),('over',max),('startsafter',max),('hold76',min),('restsnew',max),('on10',min)): print('%-18s'%(k+' '+f.__name__)+''.join('%10.4f'%f(d[k]) if k in d else '%10s'%'-' for d in D))
