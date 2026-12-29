# fast9/anyroom.py without the card's engine, for looking on the processor (seat na)
import sys, types, os
_s = open('fast9/anyroom.py', encoding='utf-8').read().replace('import torch, engine as E, plain_5 as J', 'import torch, plain_5 as J').split("if __name__ ==")[0]; exec(compile(_s, 'fast9/anyroom.py', 'exec'), globals())
