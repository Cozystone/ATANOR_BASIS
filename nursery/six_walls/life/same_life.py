"""are two life files of the home program one and the same child, to the last number?     python same_life.py LIFE LIFE"""
import os, sys, torch; D = os.path.dirname(os.path.abspath(__file__)) + '/'; a, b = (torch.load(f if ':' in f else D + f, map_location='cpu', weights_only=False) for f in sys.argv[1:3]); far = []
def walk(p, x, y):
    if torch.is_tensor(x) and torch.is_tensor(y): far.append((p, float((x.double() - y.double()).abs().max()) if x.shape == y.shape and x.numel() else 0. if x.shape == y.shape else float('inf'), x.numel()))
    elif isinstance(x, dict) and isinstance(y, dict): [walk(f'{p}.{k}', x[k], y[k]) if k in x and k in y else far.append((f'{p}.{k}', float('inf'), 1)) for k in {**x, **y}]
    elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)): far.append((p, float('inf'), 1)) if len(x) != len(y) else [walk(f'{p}[{i}]', q, r) for i, (q, r) in enumerate(zip(x, y))]
    else: far.append((p, 0. if x == y else float('inf') if not isinstance(x, (int, float)) or not isinstance(y, (int, float)) else abs(x - y), 1))
walk('life', a, b); bad = [q for q in far if q[1] > 0]; print('looks', a['looks'], b['looks'], '| things compared', len(far), 'numbers', sum(q[2] for q in far), '| not the same', len(bad), '| the farthest', max(far, key=lambda q: q[1])[:2]); [print('  ', p, d) for p, d, _ in sorted(bad, key=lambda q: -q[1])[:20]]
