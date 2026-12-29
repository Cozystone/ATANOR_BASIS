t = open('memory_seat/let_break3.py', encoding='utf-8').read()
a = "    a = base_let(p_, Fe, Pd, felt, did, late)\n    if MET[0] is None: return a\n    F2 = felt.clone(); F2[..., D_ + A_:D_ + 2 * A_] = felt[..., D_:D_ + A_]; b = base_let(p_, Fe, Pd, F2, did, late); return tuple(torch.where(MET[0], y, x) for x, y in zip(a, b))\nJ.let_go = let\n"
assert t.count(a) == 1; t = t.replace(a, "    return base_let(p_, Fe, Pd, felt, did, late)\n")      # the third form asks what was foretold of what was met by itself
print(open('na_check/door3.py', encoding='utf-8').read().count("def writer"))
open('memory_seat/let_break3.py', 'w', encoding='utf-8').write(t)
