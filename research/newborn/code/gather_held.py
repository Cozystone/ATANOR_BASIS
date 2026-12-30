"""the two days nobody will live (lives.HELD), fetched first so that they can be asked about"""
import gather, json, collections, queue, threading
s=[f for f in json.load(open(gather.LIST,encoding='utf-8'))['siblings'] if f['rfilename'].endswith('.mp4') and f['rfilename'].startswith(('A6_SHURE/DAY5','A2_ALICE/DAY7'))]
import random; random.Random(3).shuffle(s); s=sorted(s,key=lambda f:(int(f['rfilename'][-10:-8])//1)) if False else s
d=collections.defaultdict(list); [d[f['rfilename'].split('/')[0]].append(f) for f in sorted(s,key=lambda f:f['rfilename'])]; q=queue.Queue(); L=list(d.values())
for i in range(max(map(len,L))): [q.put(l[i]) for l in L if i<len(l)]
def w():
    while not q.empty(): gather.one(q.get())
T=[threading.Thread(target=w) for _ in range(3)]; [t.start() for t in T]; [t.join() for t in T]; gather.say('END held')
