"""Read-only desktop viewer. Demo is a fictional genealogy, no evaluator or GPU."""
import argparse
import colorsys
import sys
import tkinter as tk
from pathlib import Path
sys.dont_write_bytecode=True
from lineage import np,read,frame,ROW,json,admission,NAMES
from revert import reverse

BG='#09121b'
PANEL='#101f2e'
INK='#ebf4fa'
FAINT='#97afc3'
MINT='#63efd1'
GOLD='#ffca78'
FONT='Malgun Gothic'
OPS=['변경','분할 복제','삭제','유지','조상']
def color(i):
    rgb=colorsys.hsv_to_rgb((int(i)*.61803398875)%1,.62,.93)
    return '#%02x%02x%02x'%tuple(int(x*255) for x in rgb)


def demo():
    # Abstract drawing only. No genomes, loss, screen results or actual selection.
    r=np.random.default_rng(938)
    roots=np.arange(512)
    items=[]
    for t in range(51):
        p=np.tile(r.permutation(512)[:128],4) if t else np.full(512,-1)
        if t:
            roots=roots[p]
        a=np.zeros(512,ROW)
        a['parent'],a['root']=p,roots
        items.append(a)
    return items


class Viewer:
    def __init__(self,root,folder):
        self.win,self.folder=root,folder
        self.mock=None if folder else demo()
        self.groups=json.loads((folder/'config.json').read_text())['groups'] if folder else 1
        self.t,self.latest,self.focus,self.running=0,-1,None,True
        self.cache={}
        self.events=[]
        self.mapping=[]
        root.title('ATANOR · 계보 관찰실'+(' · 모의 화면' if not folder else ''))
        root.configure(bg=BG)
        root.geometry('1100x760')
        root.minsize(890,640)
        root.columnconfigure(0,weight=1)
        root.rowconfigure(2,weight=1)
        header=tk.Frame(root,bg=BG)
        header.grid(row=0,column=0,sticky='ew',padx=24,pady=(16,6))
        def label(parent,text,size,fg=INK):
            return tk.Label(parent,text=text,bg=parent['bg'],fg=fg,font=(FONT,size,'bold'))
        label(header,'ATANOR    /    혈통의 흐름',17).pack(side='left')
        label(header,'모의 계보  •  실제 진화·학습 결과 없음' if not folder else '저장된 계보  /  실시간 추적',11,GOLD if not folder else MINT).pack(side='right')
        self.stats=label(root,'기록 대기 중',14,MINT)
        self.stats.grid(row=1,column=0,sticky='w',padx=24,pady=6)
        self.canvas=tk.Canvas(root,bg=PANEL,highlightthickness=0)
        self.canvas.grid(row=2,column=0,sticky='nsew',padx=24,pady=5)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<Button-1>',self.click)
        self.info=tk.Label(root,text='',height=3,anchor='w',justify='left',
                           font=(FONT,10),bg=BG,fg=INK)
        self.info.grid(row=3,column=0,sticky='ew',padx=26,pady=(4,0))
        self.slider=tk.Scale(root,from_=0,to=50,orient='horizontal',showvalue=False,
            bg=BG,fg=INK,troughcolor='#263950',activebackground=MINT,highlightthickness=0)
        self.slider.grid(row=4,column=0,sticky='ew',padx=22)
        self.slider.bind('<ButtonRelease-1>',self.jump)
        self.slider.bind('<ButtonPress-1>',lambda e:self.stop())
        controls=tk.Frame(root,bg=BG)
        controls.grid(row=5,column=0,sticky='ew',padx=24,pady=(6,18))
        def button(txt,fn):
            b=tk.Button(controls,text=txt,command=fn,font=(FONT,10),relief='flat',
                    padx=10,pady=5,bg='#203749',fg=INK,activebackground=MINT)
            b.pack(side='left',padx=3)
            return b
        self.play=button('일시 정지',self.toggle)
        button('처음',lambda:self.goto(0))
        button('부모로',self.parent)
        button('다음 세대',lambda:self.goto(self.t+1))
        if folder:
            button('첫 후보',self.first)
            label(controls,' 집단 ',10).pack(side='left')
            self.group=tk.IntVar(value=0)
            tk.Spinbox(controls,from_=0,to=self.groups-1,width=4,textvariable=self.group,
                       state='readonly',command=self.switch).pack(side='left')
        self.gid=0
        label(controls,'점을 누르면 같은 조상의 후손을 추적합니다',9,FAINT).pack(side='right')
        self.tick()

    def switch(self):
        self.gid=self.group.get()
        self.focus=None
        self.draw()

    def stop(self):
        self.running=False
        self.play.config(text='재생' if not self.folder else '최신 추적')

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.running=True
            self.play.config(text='일시 정지')

    def goto(self,t,focus=None):
        self.stop()
        self.t=max(0,min(t,self.latest))
        self.focus=focus
        self.draw()

    def jump(self,event):
        self.goto(self.slider.get())

    def rows(self,t):
        if not self.folder:
            return self.mock[t]
        start=self.gid*512
        return read(self.folder,t)[start:start+512]

    def parent(self):
        if self.t and self.latest>=0:
            i=self.focus
            self.goto(self.t-1,int(self.rows(self.t)['parent'][i])%512 if i is not None else None)

    def first(self):
        self.stop()
        if self.events:
            t,i=self.events[0]
            self.group.set(i//512)
            self.gid=i//512
            self.goto(t,i%512)
        else:
            self.info.config(text='지금까지 개발 검사에서 새로 기준을 넘은 변이가 없습니다.')

    def tick(self):
        if self.folder:
            for _ in range(4):
                t=self.latest+1
                if not frame(self.folder,t).exists():
                    break
                rows=read(self.folder,t)
                if t:
                    ids=admission(self.folder,t,rows,read(self.folder,t-1))
                    if len(ids):
                        self.events.append((t,int(ids[0])))
                self.latest=t
            if self.running and self.latest>=0 and (self.t!=self.latest or not self.mapping):
                self.t=self.latest
                self.focus=None
                self.draw()
        else:
            self.latest=len(self.mock)-1
            if self.running:
                self.t=(self.t+1)%(self.latest+1)
                self.draw()
        self.win.after(300 if self.folder else 440,self.tick)

    def click(self,e):
        if not self.mapping:
            return
        x,y,i=min(self.mapping,key=lambda a:(a[0]-e.x)**2+(a[1]-e.y)**2)
        if (x-e.x)**2+(y-e.y)**2<190:
            self.goto(self.t,i if i!=self.focus else None)

    def counts(self,t):
        key=(self.gid,t)
        if key not in self.cache:
            self.cache[key]=np.bincount(self.rows(t)['root']%512,minlength=512)
        return self.cache[key]

    def draw(self):
        if self.latest<0:
            return
        self.slider.config(to=max(1,self.latest))
        self.slider.set(self.t)
        c=self.canvas
        c.delete('all')
        W,H=c.winfo_width(),c.winfo_height()
        rows=self.rows(self.t)
        counts=self.counts(self.t)
        title=f'{self.t:04d} 세대     /     512개체     /     남은 조상 혈통 {np.count_nonzero(counts)}개     /     최대 혈통 {counts.max()/512:.1%}'
        if self.folder:
            title+=f'     /     평균 손실 {rows["loss"].mean():.4f}'
        self.stats.config(text=title)
        def txt(x,y,s,fg=FAINT,size=10):
            c.create_text(x,y,text=s,anchor='w',fill=fg,font=(FONT,size))
        txt(22,25,'개체 512개  ·  색은 최초 조상, 위치는 혈통별 정렬',INK,11)
        split=W*.65
        dx,dy=(split-36)/32,(H-70)/16
        R=min(dx,dy)*.39
        self.mapping=[]
        ids=np.argsort(rows['root'],kind='stable')
        selected=rows[self.focus]['root'] if self.focus is not None else None
        for j,i in enumerate(ids):
            x,y=21+(j%32+.5)*dx,47+(j//32+.5)*dy
            a=rows[i]['root']
            fill=color(a) if selected is None or selected==a else '#243748'
            c.create_oval(x-R,y-R,x+R,y+R,fill=fill,outline='white' if i==self.focus else '',width=2)
            self.mapping.append((x,y,i))
        x0=split+14
        txt(x0,25,'주요 혈통의 후손 수',INK,11)
        for j,i in enumerate(np.argsort(-counts)[:5]):
            if not counts[i]:
                break
            y=58+j*27
            txt(x0,y,f'#{i:03d}',color(i))
            c.create_rectangle(x0+52,y-4,x0+52+(W-x0-125)*counts[i]/512,y+4,fill=color(i),outline='')
            txt(W-60,y,f'{counts[i]}',INK)
        txt(x0,208,'시간에 따른 혈통 점유율',INK,11)
        start=max(0,self.t-95)
        for t in range(start,self.t+1):
            x=x0+(W-x0-24)*(t-start)/(self.t-start+1)
            width=(W-x0-24)/(self.t-start+1)
            h=self.counts(t)
            y=233
            # At most one horizontal segment per display pixel.
            pixels=np.searchsorted(np.cumsum(h),(np.arange(max(1,H-290))+.5)*512/max(1,H-290))
            for a,b in zip(np.r_[0,np.where(np.diff(pixels))[0]+1],np.r_[np.where(np.diff(pixels))[0]+1,len(pixels)]):
                c.create_rectangle(x,y+a,x+width+1,y+b,fill=color(self.gid*512+pixels[a]),outline='')
        txt(x0,H-30,f'{start}세대 → {self.t}세대')
        info='집단 크기는 일정합니다. 같은 색이 늘면 한 조상의 후손이 더 많은 자리를 차지한 것입니다.'
        if self.focus is not None:
            i=self.focus
            r=rows[i]
            glob=self.gid*512+i
            info=f'개체 {glob}   /   조상 {selected}   /   같은 혈통 {counts[selected%512]}개체'
            if self.t:
                info+=f'   /   부모 {r["parent"]}'
            if self.folder:
                info+=f'   /   {OPS[r["edit"]]}   /   검사 이득 {r["gain"]:+.6f}'
                if self.t:
                    a=self.rows(self.t-1)[r['parent']%512]
                    if np.any(a['dna']!=r['dna']):
                        _,_,changes=reverse(a['dna'],r['dna'],r['edit'])
                        info+='\n'+'  |  '.join(f'{x["word"]}번 {x["before"]} → {x["after"]}' for x in changes)
                        files=sorted(self.folder.glob(f'audit-*-{self.t}-{glob}.json'))
                        if files:
                            z=json.loads(files[-1].read_text())
                            info+=f'\n독립 재검사  /  부모 {z["mean"][0]:+.6f}   자식 {z["mean"][1]:+.6f}   복구 일치   /   탐색 근거 {z["supported"]}'
                        else:
                            info+=f'\n재검사 대상 --at {self.t} {glob}   /   단순 기준 교차는 학습의 증거로 확정할 수 없습니다.'
        self.info.config(text=info)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',nargs='?',type=Path)
    args=parser.parse_args()
    window=tk.Tk()
    Viewer(window,args.folder)
    window.mainloop()
