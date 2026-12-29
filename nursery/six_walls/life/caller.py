"""A true word now and then (12-30 04:35, seat life; the lead said yes at 04:18: only at the moment food has really moved, only the true name of the thing it moved to, about one move in ten).  Runs beside keeper.py at the child's door, reads and speaks only there.
When the keeper has just moved the food and the child is not yet at it, a die of ONE is thrown; at a one, the thing that feeds now is called by its name (POST /do call).  Never at another time, and never while anybody else has been at the door in the last 60 looks, nor while a file HOLD lies here.  After a call the keeper itself leaves the food where it is for 60 looks, so the word stays true.
Writes caller_PORT.jsonl: which move (its look), the word's thing, whether the child was at it at that very look, and whether the word was true when it was heard.  Ends when a file STOP or STOP_CALLER lies here.
python caller.py PORT [ONE]"""
import sys, os, json, time, random, urllib.request
PORT, ONE = int(sys.argv[1]), int((sys.argv[2:3] or [10])[0]); assert ONE >= 1; HERE = os.path.dirname(os.path.abspath(__file__)); URL, OUT, die = f'http://127.0.0.1:{PORT}', os.path.join(HERE, f'caller_{PORT}.jsonl'), random.Random(); here = lambda f: os.path.exists(os.path.join(HERE, f))
def state(since):
    with urllib.request.urlopen(URL + f'/state?since={since}', timeout=3) as r: return json.loads(r.read())
def call(thing):
    with urllib.request.urlopen(urllib.request.Request(URL + '/do', json.dumps({'who': 'claude', 'act': 'call', 'thing': thing}).encode(), {'Content-Type': 'application/json'}), timeout=3) as r: return json.loads(r.read()).get('ok')
def write(**k):
    with open(OUT, 'a', encoding='utf-8') as f: f.write(json.dumps({'at': time.strftime('%m-%d %H:%M:%S'), **k}) + '\n')
def main():
    seen, calm, lost, wait, t_ = None, 0, 0, None, 0; write(kind='begins', port=PORT, one_in=ONE); print(f'caller at the door {PORT}, one move in {ONE}', flush=True)
    while not here('STOP') and not here('STOP_CALLER'):
        try: s = state(10 ** 9 if seen is None else seen); lost = 0
        except Exception as x:
            lost += 1; time.sleep(1); seen = None
            if lost > 300: write(kind='ends', why=f'no answer: {x!r}'[:120]); return
            continue
        first = seen is None; seen = s.get('next', seen); L = [] if first else s.get('log', []); n = s.get('looks') or 0
        if wait:      # the word has been said: what the home itself wrote of it
            c = next((x for x in L if x['kind'] == 'call' and x.get('who') == 'claude' and x.get('thing') == wait['thing']), None)
            if c: write(kind='call', **wait, went=c['went'], right=c['right'], true=s.get('feeds') == wait['thing']); wait = None
            elif time.time() - t_ > 20: write(kind='call', **wait, lost='the home wrote nothing of it'); wait = None
        elif any(x['kind'] in ('call', 'name', 'swap', 'habit') for x in L): calm = n + 60      # somebody else is here
        moves = [x for x in L if x['kind'] == 'feed']
        if not wait and len(moves) == 1 and moves[0].get('who') == 'claude' and n >= calm and not here('HOLD') and die.randrange(ONE) == 0 and s.get('alive', True):
            z = state(seen)      # once more, now: the food still there, the child not yet at it, nobody has come
            if z.get('feeds') == moves[0]['thing'] and not z.get('ate') and not z.get('log') and call(moves[0]['thing']): wait, t_ = dict(looks=z.get('looks'), thing=moves[0]['thing']), time.time()
        time.sleep(.1)
    write(kind='ends', why='STOP')
if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: write(kind='ends', why='stopped by hand')
