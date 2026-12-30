"""many_homes.py without the card: the engine is put in a drawer (it learns nothing), everything else runs as written       python try_many.py"""
import os, sys, types; S_ = 'WORK/'; HERE = S_ + 'life_home/'; Q = 'e.03/g.5/d.1/c1'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', LOAD='SHARE=.75 LONG=60 ONCE=0 BUSY=4', MOVE=f'HOUSES=p3/{Q},r2/{Q},o2/{Q}', N='6', T='128', EP='1', PART='3', SAYS_='1', DWELL='192', REBORN='2', KEEP='99', RESTLESS='.5'); os.environ.update({'MOVE': 'HOUSES=' + ','.join(f'{h}/{Q}' for h in os.environ['HOUSES_TRY'].split(','))} if 'HOUSES_TRY' in os.environ else {}); os.environ.update({'N': os.environ['N_TRY']} if 'N_TRY' in os.environ else {})
os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; import torch, plain_5 as J, infant2 as I; torch.set_num_threads(3)
def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, opts, clip=None, con=None, cnt=None, start=None, nofeel=None, pull=None): print('   push', *[tuple(x.shape) for x in (X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, cnt, nofeel, pull)], {k: tuple(v.shape) for k, v in start.items()}); return torch.zeros(len(opts), 4)
class Adam:
    def __init__(s, th): s.m, s.bad = torch.zeros(3), torch.zeros(1)
    def step(s, th, d, lr): pass
class TH(torch.Tensor): pass
BB = os.environ.get('BIRTHS', 'homen,4283,4284,4285').split(','); p = {k: v.float() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if b.split('@')[-1] == 'homen' else b.split('@')[-1]}_u300.pt" for b in BB]).items()}
OFF, o_ = {}, 0
for k, v in p.items(): OFF[k] = (o_, o_ + v[0].numel(), v.shape[1:]); o_ += v[0].numel()
THETA = torch.cat([v.flatten(1) for v in p.values()], 1)
def named(th): return {k: th[:, a_:b_].view(len(th), *s_) for k, (a_, b_, s_) in OFF.items()}
E = types.SimpleNamespace(OFF=OFF, load=lambda f: THETA.clone(), named=named, Adam=Adam, push=push, AFTER=8, XL=24, gae=lambda r, v, mk, g, l, one: r - v, gone=lambda one, opts: (one, one)); sys.modules['anyroom'] = types.SimpleNamespace(E=E, J=J, I=I, DEV=I.DEV, A=4)
def pack(st): h, S, l, t, bank, lately, leads = st; n = S.shape[2] // 2; return dict(h=h, S=S[:, :, :n], S2=S[:, :, n:], bank=bank, lately=lately, leads=leads.flatten(2))
sys.modules['kept_pull'] = types.SimpleNamespace(use=lambda E: None, pack=pack); torch.cuda.set_per_process_memory_fraction = lambda x: None; torch.cuda.get_device_properties = lambda i: types.SimpleNamespace(total_memory=1); torch.cuda.max_memory_allocated = lambda: 0; dd = torch.set_default_device; torch.set_default_device = lambda x: None
sys.argv = ['many_homes.py', 'cpu_try', '4', '7']; src = open(HERE + 'many_homes.py', encoding='utf-8').read(); exec(compile(src, 'many_homes.py', 'exec'), {'__name__': '__main__', '__file__': HERE + 'many_homes.py'})
