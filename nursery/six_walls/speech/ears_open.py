import os; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inner import J
P = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); e = P['bank.ear'][0].sigmoid(); print('sheets 1..16; ear open (0 shut, 1 open)')
for k, n in enumerate(('look', 'place', 'lamp', 'sound', 'past')): print(f'{n:6s}', ' '.join('%.2f' % float(x) for x in e[k]))
print('place cells: how far apart the three places are for a sheet (mean |tanh difference|)', ' '.join('%.2f' % float((P['bank.place'][0].tanh().view(16, 12, 3)[s][:, :, None] - P['bank.place'][0].tanh().view(16, 12, 3)[s][:, None]).abs().mean()) for s in range(16)))
print('wide wires (second sheet), size by what they hear: others', round(float(P['wide.weight'][0][:, :8].norm()), 2), 'place', round(float(P['wide.weight'][0][:, 8:11].norm()), 2), 'lamp', round(float(P['wide.weight'][0][:, 11:12].norm()), 2), 'sound', round(float(P['wide.weight'][0][:, 12:20].norm()), 2), '| the look itself', round(float(P['eye2.weight'][0].norm()), 2))
