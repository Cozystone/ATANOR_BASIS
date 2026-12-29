"""Take the inborn wire from the hand's wish away from the mouth that can picture: does it still know what to call for?   python nowish.py FILE.pt"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); sys.argv = ['x', 'none']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, absent as A; torch.set_num_threads(4); net = A.Mouth3(); net.load_state_dict(torch.load(f, map_location='cpu'))
for name, wish, far in (('as it grew', 1., None), ('without the hand\'s wish', 0., None), ('the picture only', 0., 9.), ('no picture', 1., -9.)):
    net.wish = wish; keep = net.far.bias.data.clone()
    if far is not None: net.far.bias.data[:] = far
    for hide in ('food', None): e = A.exam(net, 1024, 21, hide=hide); print(f'{name:26s} out of sight: {hide}', e['first_call'], 'picture', e['spoke_of_the_picture'], flush=True)
    net.far.bias.data.copy_(keep)
