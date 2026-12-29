"""The keeper of the food (12-30, seat life): makes food in the child's home run out now and then, through the door only, while the child goes on living untouched.
It looks at /state, as the page does, and never opens the saved life.  When the hand has met a thing it throws a die of thirty; at a one, food is set out on one of the other two (POST /do feed).  Stop it at any time (Ctrl-C, or a file named STOP beside it): food then stays where it is, and the home is again as it was before.
Words must stay true: whenever somebody else has done something at the door, food is left where it is for the next 60 looks; and while a file named HOLD lies beside it, nothing is moved at all.  (Who calls first after a silence should read 'feeds' and call at once, or lay down HOLD first.)
Beside itself it writes keeper_PORT.jsonl: every move, what the hand tried afterwards, and after how many looks it was at the food again: the measure we have for the copies, now for the child itself.
python keeper.py PORT [lot|round] [ONE_IN] [SECONDS]
  lot    either of the other two (the home '^', measured for a whole day by two of us)
  round  always the same way round: red, yellow, blue, red ('=')
Every feed is somebody at the door for the home, so its nap (after 300 quiet looks) hardly ever comes; that home, too, was measured for a day."""
import sys, os, json, time, random, urllib.request
PORT, WAY, ONE, SEC = int(sys.argv[1]), (sys.argv[2:3] or ['lot'])[0], int((sys.argv[3:4] or [30])[0]), float((sys.argv[4:5] or [.25])[0]); assert WAY in ('lot', 'round') and ONE > 1
HERE = os.path.dirname(os.path.abspath(__file__)); URL, OUT, STOP = f'http://127.0.0.1:{PORT}', os.path.join(HERE, f'keeper_{PORT}.jsonl'), os.path.join(HERE, 'STOP'); THINGS = ['red', 'blue', 'yellow']; die = random.Random()
def state(since):
    with urllib.request.urlopen(URL + f'/state?since={since}', timeout=3) as r: return json.loads(r.read())
def feed(thing):
    q = urllib.request.Request(URL + '/do', json.dumps({'who': 'claude', 'act': 'feed', 'thing': thing}).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(q, timeout=3) as r: return json.loads(r.read()).get('ok')
def write(**k):
    with open(OUT, 'a', encoding='utf-8') as f: f.write(json.dumps({'at': time.strftime('%m-%d %H:%M:%S'), **k}) + '\n')
def main():
    last, ask, tried, since, lost, seen, mine, calm = None, None, [], 0, 0, None, None, 0; write(kind='begins', port=PORT, way=WAY, one_in=ONE); print(f'keeper at the door {PORT}, {WAY}, one touch in {ONE}; a file STOP in {HERE} ends it', flush=True)
    while not os.path.exists(STOP):
        try: s = state(10 ** 9 if seen is None else seen); lost = 0
        except Exception as x:      # nobody answers: wait, touch nothing; give up after five minutes
            lost += 1; time.sleep(min(5, SEC * 4)); last = seen = None
            if lost * min(5, SEC * 4) > 300: write(kind='ends', why=f'no answer: {x!r}'[:120]); return
            continue
        others = [x for x in s.get('log', []) if x['kind'] in ('feed', 'call', 'name', 'swap', 'habit') and not (x['kind'] == 'feed' and x.get('thing') == mine)]; mine = None if any(x['kind'] == 'feed' for x in s.get('log', [])) else mine; seen = s.get('next', seen)      # what others did at the door since we last looked
        n = s.get('looks')
        if others: calm = (n or 0) + 60
        if n is None or n == last: time.sleep(SEC); continue
        new = 1 if last is None or n < last else n - last; last = n; went, food = s['went'], s['feeds']
        if ask:      # a move is under way: what does the hand try until it is at the food again?
            since += new
            if food == ask['to']:
                if went in THINGS and (not tried or tried[-1] != went): tried.append(went)
                if went == food:
                    other = [x for x in tried if x != ask['frm']]; write(kind='move', **ask, tried=tried[:12], first_other=other[0] if other else None, right=bool(other) and other[0] == food, after=since, belly=s.get('belly')); ask = None
            elif since > 5: write(kind='move', **ask, tried=tried[:12], lost='food was moved by somebody else', after=since); ask = None
        elif went in THINGS and n >= calm and not os.path.exists(os.path.join(HERE, 'HOLD')) and s.get('alive', True) and any(die.randrange(ONE) == 0 for _ in range(new)):
            i = THINGS.index(food); to = THINGS[(i + (die.choice((1, 2)) if WAY == 'lot' else 2)) % 3]
            mine = to
            if feed(to): ask, tried, since = dict(looks=n, frm=food, to=to), [], 0
        time.sleep(SEC)
    write(kind='ends', why='STOP')
if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: write(kind='ends', why='stopped by hand')
